"""
Segmentation metrics for polyp benchmarks.

Primary metrics follow the PraNet / Polyp-PVT evaluation protocol so that numbers
remain directly comparable to published baselines:
  - the prediction is min-max normalised to [0, 1] at ground-truth resolution
  - Dice / IoU are computed on the *continuous* prediction (soft overlap)

Thresholded (@0.5) variants are also returned. They are not the protocol numbers,
but they are reported in the ablation log as a robustness check: a large soft/hard
gap indicates a poorly calibrated prediction rather than a genuinely better mask.
"""

import numpy as np

EPS = 1e-8


def _soft_scores(pred: np.ndarray, gt: np.ndarray):
    """Dice and IoU on a continuous prediction against a binary ground truth."""
    pred = pred.astype(np.float64).ravel()
    gt = gt.astype(np.float64).ravel()

    inter = float((pred * gt).sum())
    psum = float(pred.sum())
    gsum = float(gt.sum())

    dice = (2.0 * inter + EPS) / (psum + gsum + EPS)
    iou = (inter + EPS) / (psum + gsum - inter + EPS)
    return dice, iou


def _hard_scores(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5):
    """Dice and IoU after thresholding the prediction."""
    pred = (pred >= thr).astype(np.float64).ravel()
    gt = gt.astype(np.float64).ravel()

    inter = float((pred * gt).sum())
    psum = float(pred.sum())
    gsum = float(gt.sum())

    dice = (2.0 * inter + EPS) / (psum + gsum + EPS)
    iou = (inter + EPS) / (psum + gsum - inter + EPS)
    return dice, iou


def normalize_prediction(res: np.ndarray) -> np.ndarray:
    """Min-max normalise a prediction map to [0, 1] (Polyp-PVT protocol)."""
    lo, hi = float(res.min()), float(res.max())
    return (res - lo) / (hi - lo + EPS)


def binarize_gt(gt: np.ndarray) -> np.ndarray:
    """Binarise a ground-truth mask. Masks are stored as 0/255 uint8."""
    gt = gt.astype(np.float64)
    hi = float(gt.max())
    if hi > 0:
        gt = gt / hi
    return (gt >= 0.5).astype(np.float64)


class MetricAccumulator:
    """Accumulates per-image scores and reports per-dataset means."""

    def __init__(self):
        self.dice, self.iou, self.dice_t, self.iou_t = [], [], [], []

    def add(self, pred: np.ndarray, gt: np.ndarray):
        d, i = _soft_scores(pred, gt)
        dt, it = _hard_scores(pred, gt)
        self.dice.append(d)
        self.iou.append(i)
        self.dice_t.append(dt)
        self.iou_t.append(it)

    @property
    def count(self) -> int:
        return len(self.dice)

    def result(self) -> dict:
        if self.count == 0:
            return {'dice': 0.0, 'iou': 0.0, 'dice_thr': 0.0, 'iou_thr': 0.0, 'n': 0}
        return {
            'dice': float(np.mean(self.dice)),
            'iou': float(np.mean(self.iou)),
            'dice_thr': float(np.mean(self.dice_t)),
            'iou_thr': float(np.mean(self.iou_t)),
            'n': self.count,
        }
