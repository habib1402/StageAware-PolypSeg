"""
Deterministic train/validation split carved from the 1450-image training set.

Protocol notes (these matter for the paper):

  * The 1450/five-benchmark protocol itself is NOT changed. The validation split
    is carved strictly out of the 1450 *training* images, so no evaluation image
    is ever seen, and the test protocol stays comparable to published baselines.

  * The split is stratified by source. The PraNet training set is 900 Kvasir-SEG
    images (hash-style filenames, variable resolution) plus 550 CVC-ClinicDB
    images (numeric filenames, all 384x288). An unstratified random split would
    give a validation set with a drifting source mix across runs.

  * The split is controlled by `split_seed`, which is deliberately INDEPENDENT of
    the run seed. Every seed in a multi-seed study therefore selects on exactly
    the same validation images; only initialisation and batch order vary. If the
    split moved with the run seed, seed-to-seed variance would confound model
    variance with selection-set variance.

  * The resulting file lists are written to a JSON manifest so anyone can
    verify that the split was fixed across all reported runs.
"""

import json
import logging
import random
from pathlib import Path
from typing import List, Tuple

VALID_IMG_EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def _source_of(stem: str) -> str:
    """CVC-ClinicDB images are numerically named; Kvasir-SEG images are not."""
    return 'ClinicDB' if stem.isdigit() else 'Kvasir'


def _list_pairs(image_root: Path, gt_root: Path) -> List[Tuple[str, str]]:
    images = []
    for ext in VALID_IMG_EXT:
        images.extend(image_root.glob(f'*{ext}'))
        images.extend(image_root.glob(f'*{ext.upper()}'))

    pairs = []
    for img in sorted(images):
        gt = gt_root / f'{img.stem}.png'
        if gt.exists():
            pairs.append((str(img), str(gt)))
        else:
            logging.warning(f'No mask for training image {img}; excluded.')
    return pairs


def make_split(image_root, gt_root, val_frac: float = 0.1,
               split_seed: int = 42, manifest_path=None):
    """
    Build a stratified train/val split.

    Returns (train_pairs, val_pairs), each a list of (image_path, mask_path).
    """
    image_root, gt_root = Path(image_root), Path(gt_root)
    pairs = _list_pairs(image_root, gt_root)
    if not pairs:
        raise ValueError(f'No image/mask pairs found under {image_root}')

    strata = {}
    for p in pairs:
        strata.setdefault(_source_of(Path(p[0]).stem), []).append(p)

    rng = random.Random(split_seed)
    train_pairs, val_pairs = [], []
    for source in sorted(strata):
        items = sorted(strata[source])
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac)))
        val_pairs.extend(items[:n_val])
        train_pairs.extend(items[n_val:])

    train_pairs.sort()
    val_pairs.sort()

    counts = {
        s: {
            'total': len(strata[s]),
            'val': sum(1 for p in val_pairs if _source_of(Path(p[0]).stem) == s),
            'train': sum(1 for p in train_pairs if _source_of(Path(p[0]).stem) == s),
        }
        for s in sorted(strata)
    }

    logging.info(f'Split (split_seed={split_seed}, val_frac={val_frac}): '
                 f'{len(train_pairs)} train / {len(val_pairs)} val; per-source {counts}')

    if manifest_path is not None:
        manifest = {
            'split_seed': split_seed,
            'val_frac': val_frac,
            'image_root': str(image_root),
            'gt_root': str(gt_root),
            'counts': counts,
            'n_train': len(train_pairs),
            'n_val': len(val_pairs),
            'val_images': [Path(p[0]).name for p in val_pairs],
        }
        Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=2)

    return train_pairs, val_pairs
