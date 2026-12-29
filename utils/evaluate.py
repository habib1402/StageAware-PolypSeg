"""
Evaluation shared by the validation loop and the final test-set reporting.

Fixes two defects in the original in-train evaluator:

  1. It iterated `range(len(os.listdir(gt_root)))` while the dataset's own length
     came from the *image* glob, and it divided the Dice sum by that directory
     count regardless of how many images actually evaluated. Any load failure
     was swallowed by a bare `except` and silently deflated the mean. Here the
     denominator is the number of successfully evaluated images, and any
     shortfall is raised rather than absorbed.
  2. Only Dice was computed; mIoU was not available at all.

Prediction protocol: the main output P only (auxiliary heads are ignored), bilinearly resized to the native
ground-truth resolution, sigmoid-ed, then min-max normalised.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image

from utils.metrics import MetricAccumulator, binarize_gt, normalize_prediction

VALID_IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')

_IMG_NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def list_pairs(image_root, gt_root) -> List[Tuple[str, str]]:
    """Pair every image with its same-stem mask. Raises on any unpaired image."""
    image_root, gt_root = Path(image_root), Path(gt_root)
    images = []
    for ext in VALID_IMG_EXT:
        images.extend(image_root.glob(f'*{ext}'))
        images.extend(image_root.glob(f'*{ext.upper()}'))

    pairs, missing = [], []
    for img in sorted(set(images)):
        gt = gt_root / f'{img.stem}.png'
        if not gt.exists():
            for alt in ('.tif', '.tiff', '.jpg', '.bmp'):
                cand = gt_root / f'{img.stem}{alt}'
                if cand.exists():
                    gt = cand
                    break
        if gt.exists():
            pairs.append((str(img), str(gt)))
        else:
            missing.append(img.name)

    if missing:
        raise FileNotFoundError(
            f'{len(missing)} image(s) under {image_root} have no mask in {gt_root}: '
            f'{missing[:5]}{"..." if len(missing) > 5 else ""}')
    return pairs


def predict_logits(model, x):
    """Only the main prediction P is used at inference (auxiliary heads are
    training-time deep supervision)."""
    out = model(x)
    return out[0] if isinstance(out, (tuple, list)) else out


@torch.no_grad()
def evaluate_pairs(model, pairs: List[Tuple[str, str]], testsize: int = 352,
                   device: str = 'cuda') -> dict:
    """Evaluate on an explicit (image, mask) list. Returns the metric dict."""
    model.eval()
    acc = MetricAccumulator()
    resize = transforms.Resize((testsize, testsize))

    for img_path, gt_path in pairs:
        image = Image.open(img_path).convert('RGB')
        gt = np.asarray(Image.open(gt_path).convert('L'))

        x = _IMG_NORM(transforms.functional.to_tensor(resize(image))).unsqueeze(0).to(device)

        res = predict_logits(model, x)
        res = F.interpolate(res, size=gt.shape, mode='bilinear', align_corners=False)
        pred = normalize_prediction(torch.sigmoid(res).cpu().numpy().squeeze())

        acc.add(pred, binarize_gt(gt))

    if acc.count != len(pairs):
        raise RuntimeError(f'Evaluated {acc.count} of {len(pairs)} images')
    return acc.result()


def evaluate_dataset(model, test_root, dataset_name: str, testsize: int = 352,
                     device: str = 'cuda') -> dict:
    """Evaluate on one named benchmark directory (images/ + masks/)."""
    data_path = Path(test_root) / dataset_name
    pairs = list_pairs(data_path / 'images', data_path / 'masks')
    result = evaluate_pairs(model, pairs, testsize, device)
    logging.info(f'{dataset_name}: n={result["n"]} '
                 f'dice={result["dice"]:.4f} iou={result["iou"]:.4f}')
    return result


def evaluate_all(model, test_root, datasets: List[str], testsize: int = 352,
                 device: str = 'cuda') -> dict:
    """Evaluate on every benchmark and add the unweighted 5-set mean."""
    per_set = {d: evaluate_dataset(model, test_root, d, testsize, device) for d in datasets}
    per_set['mean'] = {
        'dice': float(np.mean([per_set[d]['dice'] for d in datasets])),
        'iou': float(np.mean([per_set[d]['iou'] for d in datasets])),
        'dice_thr': float(np.mean([per_set[d]['dice_thr'] for d in datasets])),
        'iou_thr': float(np.mean([per_set[d]['iou_thr'] for d in datasets])),
        'n': sum(per_set[d]['n'] for d in datasets),
    }
    return per_set
