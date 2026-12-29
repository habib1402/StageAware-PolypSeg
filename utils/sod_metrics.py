"""
The standard polyp / salient-object metric suite: S-measure, E-measure,
weighted F-measure and MAE, alongside Dice and IoU.

These are the metrics reported in the PraNet / Polyp-PVT / HarDNet-MSEG line of
work and in this repository's own results/result.txt, and they are what a
standard polyp-segmentation table needs, beyond Dice and IoU.

References:
  S-measure          Fan et al., ICCV 2017, "Structure-measure: A New Way to
                     Evaluate Foreground Maps"
  E-measure          Fan et al., IJCAI 2018, "Enhanced-alignment Measure for
                     Binary Foreground Map Evaluation"
  weighted F-measure Margolin et al., CVPR 2014, "How to Evaluate Foreground
                     Maps?"

Convention throughout: `pred` is a float map in [0, 1] at ground-truth
resolution; `gt` is boolean. This matches the Polyp-PVT protocol, where the
prediction is min-max normalised and left continuous rather than thresholded.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

EPS = 1e-8


# --------------------------------------------------------------------------- #
# MAE
# --------------------------------------------------------------------------- #

def mae(pred, gt):
    return float(np.abs(pred - gt.astype(np.float64)).mean())


# --------------------------------------------------------------------------- #
# S-measure
# --------------------------------------------------------------------------- #

def _object_score(pred, gt_mask):
    if gt_mask.sum() == 0:
        return 0.0
    x = pred[gt_mask]
    mu = x.mean()
    sigma = x.std()
    return float(2.0 * mu / (mu * mu + 1.0 + sigma + EPS))


def _s_object(pred, gt):
    fg = _object_score(pred, gt)
    bg = _object_score(1.0 - pred, ~gt)
    u = gt.mean()
    return u * fg + (1.0 - u) * bg


def _centroid(gt):
    h, w = gt.shape
    if gt.sum() == 0:
        return h // 2, w // 2
    ys, xs = np.nonzero(gt)
    return int(round(ys.mean())), int(round(xs.mean()))


def _ssim(pred, gt):
    n = pred.size
    if n == 0:
        return 0.0
    gt = gt.astype(np.float64)
    mx, my = pred.mean(), gt.mean()
    sx = ((pred - mx) ** 2).sum() / (n - 1 + EPS)
    sy = ((gt - my) ** 2).sum() / (n - 1 + EPS)
    sxy = ((pred - mx) * (gt - my)).sum() / (n - 1 + EPS)

    num = 4.0 * mx * my * sxy
    den = (mx * mx + my * my) * (sx + sy)
    if den > EPS:
        return float(num / (den + EPS))
    if abs(num) < EPS and abs(den) < EPS:
        return 1.0
    return 0.0


def _s_region(pred, gt):
    cy, cx = _centroid(gt)
    h, w = gt.shape
    total = float(h * w)

    quads = [
        (slice(0, cy), slice(0, cx)),
        (slice(0, cy), slice(cx, w)),
        (slice(cy, h), slice(0, cx)),
        (slice(cy, h), slice(cx, w)),
    ]
    score = 0.0
    for ys, xs in quads:
        p, g = pred[ys, xs], gt[ys, xs]
        if p.size == 0:
            continue
        score += _ssim(p, g) * (p.size / total)
    return score


def s_measure(pred, gt, alpha=0.5):
    y = gt.mean()
    if y == 0:
        return float(1.0 - pred.mean())
    if y == 1:
        return float(pred.mean())
    return float(max(0.0, alpha * _s_object(pred, gt) + (1 - alpha) * _s_region(pred, gt)))


# --------------------------------------------------------------------------- #
# E-measure
# --------------------------------------------------------------------------- #

def _enhanced_alignment(pred_bin, gt):
    """Enhanced alignment term for one binarised prediction."""
    n = gt.size
    fg_gt = gt.sum()

    if fg_gt == 0:                       # empty GT
        return float(1.0 - pred_bin.mean())
    if fg_gt == n:                       # full GT
        return float(pred_bin.mean())

    d_pred = pred_bin - pred_bin.mean()
    d_gt = gt.astype(np.float64) - gt.mean()

    align = 2.0 * d_gt * d_pred / (d_gt * d_gt + d_pred * d_pred + EPS)
    enhanced = ((align + 1.0) ** 2) / 4.0
    return float(enhanced.sum() / (n - 1 + EPS))


def e_measure_curve_slow(pred, gt, n_thresholds=256):
    """Reference implementation: binarise once per threshold."""
    return np.array([
        _enhanced_alignment((pred >= t).astype(np.float64), gt)
        for t in np.linspace(0, 1, n_thresholds)
    ])


def e_measure_curve(pred, gt, n_thresholds=256):
    """
    E-measure across thresholds; returns the full curve. Same result as
    e_measure_curve_slow, computed in closed form: for a binary prediction the
    alignment term takes only four values (prediction 0/1 x ground truth 0/1),
    so each threshold needs only the four pixel counts, which come from the
    sorted foreground and background prediction values.
    """
    n = gt.size
    fg = int(gt.sum())
    ts = np.linspace(0, 1, n_thresholds)
    pf = np.sort(pred[gt].ravel())
    pb = np.sort(pred[~gt].ravel())
    tp = len(pf) - np.searchsorted(pf, ts, side='left')     # gt 1, pred >= t
    fp = len(pb) - np.searchsorted(pb, ts, side='left')     # gt 0, pred >= t
    mu = (tp + fp) / n
    if fg == 0:
        return 1.0 - mu
    if fg == n:
        return mu
    g = fg / n

    def enh(dg, dp):
        al = 2.0 * dg * dp / (dg * dg + dp * dp + EPS)
        return ((al + 1.0) ** 2) / 4.0

    total = (tp * enh(1 - g, 1 - mu) + (fg - tp) * enh(1 - g, -mu)
             + fp * enh(-g, 1 - mu) + (n - fg - fp) * enh(-g, -mu))
    return total / (n - 1 + EPS)


def e_measure_adaptive(pred, gt):
    """Adaptive E-measure: threshold at twice the prediction mean."""
    thr = min(2.0 * pred.mean(), 1.0)
    return _enhanced_alignment((pred >= thr).astype(np.float64), gt)


# --------------------------------------------------------------------------- #
# weighted F-measure
# --------------------------------------------------------------------------- #

def weighted_f_measure(pred, gt, beta2=1.0):
    """Margolin et al. 2014. Penalises errors by distance from the object."""
    if gt.sum() == 0:
        return 0.0

    gt_f = gt.astype(np.float64)
    e = np.abs(pred - gt_f)

    # nearest foreground pixel for every background pixel
    dst, idx = distance_transform_edt(~gt, return_indices=True)

    # Et: background errors inherit the error of their nearest foreground pixel
    et = e.copy()
    et[~gt] = e[idx[0][~gt], idx[1][~gt]]

    # spatial smoothing of the dependency (7x7, sigma 5 in the reference impl.)
    ea = gaussian_filter(et, sigma=5.0, truncate=0.6, mode='constant')

    min_e_ea = e.copy()
    better = gt & (ea < e)
    min_e_ea[better] = ea[better]

    # pixel importance: falls off with distance from the object
    b = np.where(gt, 1.0, 2.0 - np.exp(np.log(0.5) / 5.0 * dst))
    ew = min_e_ea * b

    tpw = gt_f.sum() - ew[gt].sum()
    fpw = ew[~gt].sum()

    recall = 1.0 - ew[gt].mean()
    precision = tpw / (tpw + fpw + EPS)

    if precision + recall < EPS:
        return 0.0
    return float((1 + beta2) * precision * recall / (beta2 * precision + recall + EPS))


# --------------------------------------------------------------------------- #
# aggregate
# --------------------------------------------------------------------------- #

def all_metrics(pred, gt, e_thresholds=256):
    """
    Full suite for one image.

    pred: float map in [0,1], gt: boolean, both at ground-truth resolution.
    Dice/IoU are the soft (unthresholded) values used everywhere else in this
    repository, so they stay consistent with the ablation log.
    """
    gt_f = gt.astype(np.float64)
    inter = float((pred * gt_f).sum())
    psum, gsum = float(pred.sum()), float(gt_f.sum())

    em = e_measure_curve(pred, gt, e_thresholds)

    return {
        'dice': (2 * inter + EPS) / (psum + gsum + EPS),
        'iou': (inter + EPS) / (psum + gsum - inter + EPS),
        'wFmeasure': weighted_f_measure(pred, gt),
        'Smeasure': s_measure(pred, gt),
        'meanEm': float(em.mean()),
        'maxEm': float(em.max()),
        'adpEm': e_measure_adaptive(pred, gt),
        'MAE': mae(pred, gt),
    }


METRIC_KEYS = ['dice', 'iou', 'wFmeasure', 'Smeasure', 'meanEm', 'maxEm', 'adpEm', 'MAE']
