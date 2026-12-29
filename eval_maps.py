"""
Scores saved prediction maps with one evaluation code for every method.

    python3 eval_maps.py --maps <root with CVC-300/ CVC-ClinicDB/ ...> --name <method>
    python3 eval_maps.py --all_competitors

For each ground-truth mask, the map with the same stem is loaded, resized to the
mask size (bilinear) if needed, scaled to [0,1] and min-max normalised (the
protocol applied to our own model), then scored with Dice, IoU, weighted
F-measure (beta^2 = 1), S-measure, mean E-measure, MAE, HD95 and Boundary IoU
(HD95/BIoU on the map binarised at 0.5). Output:
  results/maps_eval/<name>/per_image.csv, summary.json
A missing map raises an error instead of being skipped.
"""

import argparse
import csv
import json
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image

from utils.ablation_log import DATASETS
from utils.boundary_metrics import boundary_iou, hd95
from utils.metrics import binarize_gt, normalize_prediction
from utils.sod_metrics import all_metrics

GT_ROOT = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset')
COMP_ROOT = os.environ.get('COMP_MAPS', 'competitors/maps')
KEYS = ['dice', 'iou', 'wFmeasure', 'Smeasure', 'meanEm', 'MAE', 'hd95', 'biou']


def _find(folder, stem):
    for ext in ('.png', '.jpg', '.bmp', '.tif'):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'no map for {stem} in {folder}')


def score_one(job):
    ds, gt_path, map_dir = job
    stem = os.path.splitext(os.path.basename(gt_path))[0]
    gt = binarize_gt(np.asarray(Image.open(gt_path).convert('L'))).astype(bool)
    mp = Image.open(_find(map_dir, stem)).convert('L')
    if mp.size != (gt.shape[1], gt.shape[0]):
        mp = mp.resize((gt.shape[1], gt.shape[0]), Image.BILINEAR)
    pred = normalize_prediction(np.asarray(mp, dtype=np.float64) / 255.0)
    m = all_metrics(pred, gt)
    pb = pred >= 0.5
    return {'dataset': ds, 'image': stem,
            **{k: m[k] for k in ['dice', 'iou', 'wFmeasure', 'Smeasure', 'meanEm', 'MAE']},
            'hd95': hd95(pb, gt), 'biou': boundary_iou(pb, gt), 'area_frac': float(gt.mean())}


def evaluate(maps_root, name, out_root='results/maps_eval', procs=6):
    jobs = []
    present = [d for d in DATASETS if os.path.isdir(os.path.join(maps_root, d))
               and os.listdir(os.path.join(maps_root, d))]
    for ds in present:
        gdir = os.path.join(GT_ROOT, ds, 'masks')
        for g in sorted(os.listdir(gdir)):
            jobs.append((ds, os.path.join(gdir, g), os.path.join(maps_root, ds)))
    with Pool(procs) as pool:
        rows = pool.map(score_one, jobs, chunksize=8)
    summary = {}
    for ds in present:
        rs = [r for r in rows if r['dataset'] == ds]
        summary[ds] = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}
        summary[ds]['n'] = len(rs)
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(os.path.join(out, 'summary.json'), 'w'), indent=2)
    print(name, ' '.join(f'{d[:8]}={summary[d]["dice"]:.3f}' for d in present), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--maps')
    p.add_argument('--name')
    p.add_argument('--all_competitors', action='store_true')
    p.add_argument('--procs', type=int, default=6)
    a = p.parse_args()
    if a.all_competitors:
        for m in sorted(os.listdir(COMP_ROOT)):
            if os.path.isdir(os.path.join(COMP_ROOT, m)):
                evaluate(os.path.join(COMP_ROOT, m), m, procs=a.procs)
    else:
        evaluate(a.maps, a.name, procs=a.procs)
