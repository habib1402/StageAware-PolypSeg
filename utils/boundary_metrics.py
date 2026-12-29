"""
Boundary-specific metrics: HD95 and Boundary IoU, on the prediction
binarised at 0.5 (after the protocol's min-max normalisation).

HD95: 95th percentile of the symmetric surface distance, in pixels at the
ground-truth resolution. Empty-vs-nonempty cases return the image diagonal
(the largest possible distance), so a missed lesion is penalised and not skipped.

Boundary IoU (Cheng et al., CVPR 2021): IoU between the band of width d inside
each mask's contour, d = 2 % of the image diagonal (the paper's default).
"""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _surface(mask):
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3)), border_value=0)


def hd95(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    diag = float(np.hypot(*gt.shape))
    if not pred.any() and not gt.any():
        return 0.0
    if not pred.any() or not gt.any():
        return diag
    sp, sg = _surface(pred), _surface(gt)
    dt_g = distance_transform_edt(~sg)
    dt_p = distance_transform_edt(~sp)
    d = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(d, 95))


def _inner_band(mask, d):
    if not mask.any():
        return mask
    dist = distance_transform_edt(mask)          # distance to background
    return mask & (dist <= d)


def boundary_iou(pred, gt, dilation_ratio=0.02):
    pred, gt = pred.astype(bool), gt.astype(bool)
    if not pred.any() and not gt.any():
        return 1.0
    d = max(1, int(round(dilation_ratio * np.hypot(*gt.shape))))
    bp, bg = _inner_band(pred, d), _inner_band(gt, d)
    union = (bp | bg).sum()
    return float((bp & bg).sum() / union) if union else 1.0
