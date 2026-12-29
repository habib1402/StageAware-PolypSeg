"""
Segmentation objectives.

`structure` is the unchanged PraNet/Polyp-PVT baseline (weighted BCE + weighted
IoU). `structure_ftversky` replaces the symmetric IoU term with a Focal Tversky
term that penalises false negatives harder than false positives -- see H3 in
docs/HYPOTHESES.md for the motivation.
"""

import torch
import torch.nn.functional as F


def _boundary_weight(mask, kernel_size=31):
    """PraNet's boundary emphasis map: 1 + 5*|avgpool(mask) - mask|."""
    return 1 + 5 * torch.abs(
        F.avg_pool2d(mask, kernel_size=kernel_size, stride=1, padding=kernel_size // 2) - mask)


def structure_loss(pred, mask):
    """Weighted BCE + weighted IoU (PraNet). Baseline objective, unchanged."""
    weit = _boundary_weight(mask)

    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred_s = torch.sigmoid(pred)
    inter = ((pred_s * mask) * weit).sum(dim=(2, 3))
    union = ((pred_s + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (wbce + wiou).mean()


def structure_ftversky_loss(pred, mask, alpha=0.3, beta=0.7, gamma=0.75):
    """
    Weighted BCE + weighted Focal Tversky.

    Tversky index TI = TP / (TP + alpha*FP + beta*FN). With beta > alpha a missed
    polyp pixel costs more than a false alarm, which is the asymmetry H3 tests.
    The focal exponent (1 - TI)^gamma concentrates gradient on images that are
    still badly segmented -- on this benchmark that is the small, low-contrast
    ETIS/ColonDB cases rather than the large Kvasir ones.

    alpha + beta = 1 by convention; alpha = beta = 0.5 recovers Dice.
    The same boundary weighting as the baseline is retained so that H3 isolates
    the FP/FN asymmetry and not the presence of boundary emphasis.
    """
    weit = _boundary_weight(mask)

    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred_s = torch.sigmoid(pred)
    tp = ((pred_s * mask) * weit).sum(dim=(2, 3))
    fp = ((pred_s * (1 - mask)) * weit).sum(dim=(2, 3))
    fn = (((1 - pred_s) * mask) * weit).sum(dim=(2, 3))

    ti = (tp + 1) / (tp + alpha * fp + beta * fn + 1)
    ftversky = torch.pow(1 - ti, gamma)

    return (wbce + ftversky).mean()


def edge_target(mask, k=5):
    """Contour band of the binarised mask: dilation minus erosion with a k x k
    window (about k-1 px wide), used to supervise the round-4 edge head."""
    m = (mask > 0.5).float()
    dil = F.max_pool2d(m, k, 1, k // 2)
    ero = -F.max_pool2d(-m, k, 1, k // 2)
    return dil - ero


def edge_loss(pred, mask, k=5):
    """Class-balanced BCE + Dice on the contour band. Edge pixels are rare
    (about 2-5 % of the image), so BCE is weighted by neg/pos per image; the Dice
    term keeps the loss informative when the band is very thin. Computed in fp32."""
    pred = pred.float()
    e = edge_target(mask.float(), k)
    pos = e.sum(dim=(2, 3), keepdim=True)
    neg = e[0].numel() - pos
    w = torch.where(e > 0, neg / (pos + 1), torch.ones_like(e))
    bce = (F.binary_cross_entropy_with_logits(pred, e, reduction='none') * w).sum(dim=(2, 3)) \
        / w.sum(dim=(2, 3))
    p = torch.sigmoid(pred)
    dice = 1 - (2 * (p * e).sum(dim=(2, 3)) + 1) / (p.sum(dim=(2, 3)) + e.sum(dim=(2, 3)) + 1)
    return (bce + dice).mean()


def get_loss(name):
    if name == 'structure':
        return structure_loss
    if name == 'structure_ftversky':
        return structure_ftversky_loss
    raise ValueError(f'unknown loss: {name}')
