"""
Append-only ablation log.

One CSV row per (run, selection criterion). Every row carries the change being
tested, the seed, the selection criterion, all five test-set scores in Dice and
IoU, the 5-set means, and the complete training configuration as JSON -- i.e.
everything needed to reconstruct a paper ablation table without going back to
the training logs.
"""

import csv
import json
import os
from datetime import datetime

DATASETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']

FIELDS = (
    ['run_id', 'timestamp', 'step', 'tag', 'seed', 'criterion', 'selected_epoch', 'val_dice']
    + [f'{d}_{m}' for d in DATASETS for m in ('dice', 'iou')]
    + ['mDice', 'mIoU', 'mDice_thr', 'mIoU_thr', 'config']
)


def append_row(path, run_id, step, tag, seed, criterion, selected_epoch,
               val_dice, per_set, config):
    """Append one result row, writing the header if the file is new."""
    exists = os.path.exists(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    row = {
        'run_id': run_id,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'step': step,
        'tag': tag,
        'seed': seed,
        'criterion': criterion,
        'selected_epoch': selected_epoch,
        'val_dice': round(val_dice, 6) if val_dice is not None else '',
        'mDice': round(per_set['mean']['dice'], 6),
        'mIoU': round(per_set['mean']['iou'], 6),
        'mDice_thr': round(per_set['mean']['dice_thr'], 6),
        'mIoU_thr': round(per_set['mean']['iou_thr'], 6),
        'config': json.dumps(config, sort_keys=True),
    }
    for d in DATASETS:
        row[f'{d}_dice'] = round(per_set[d]['dice'], 6)
        row[f'{d}_iou'] = round(per_set[d]['iou'], 6)

    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if not exists:
            w.writeheader()
        w.writerow(row)

    return row
