"""
Full evaluation of one trained run.

    python3 Test.py --run runs/<run_id> [--ckpt best_val] [--gpu 1] [--save_maps]

Writes into the run folder:
  test_<ckpt>/per_image.csv   one row per test image: Dice, IoU, wFm, S, mE, MAE,
                              HD95, Boundary IoU, lesion-area fraction (for the
                              size-stratified analysis and paired significance tests)
  test_<ckpt>/summary.json    per-dataset means
  test_<ckpt>/maps/<ds>/*.png prediction maps (with --save_maps)

Protocol: main output P only; bilinear resize to the ground-truth size,
sigmoid, min-max normalisation (Polyp-PVT protocol). Dice/IoU on the continuous
map; HD95 and Boundary IoU on the map binarised at 0.5.
"""

import argparse
import csv
import json
import os
import sys


def _early_gpu_select():
    for i, a in enumerate(sys.argv):
        if a == '--gpu' and i + 1 < len(sys.argv):
            os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]


_early_gpu_select()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402

from lib.model import StageAwareNet  # noqa: E402
from utils.ablation_log import DATASETS  # noqa: E402
from utils.boundary_metrics import boundary_iou, hd95  # noqa: E402
from utils.evaluate import list_pairs, predict_logits  # noqa: E402
from utils.metrics import binarize_gt, normalize_prediction  # noqa: E402
from utils.sod_metrics import all_metrics  # noqa: E402

NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
KEYS = ['dice', 'iou', 'wFmeasure', 'Smeasure', 'meanEm', 'MAE', 'hd95', 'biou']


def load_run(run_dir, ckpt, device):
    from Train import model_kwargs
    cfg = argparse.Namespace(**json.load(open(os.path.join(run_dir, 'config.json'))))
    model = StageAwareNet(**model_kwargs(cfg)).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, f'{ckpt}.pth'), map_location=device))
    return model.eval(), cfg


@torch.no_grad()
def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, cfg = load_run(args.run, args.ckpt, device)
    out_dir = os.path.join(args.run, f'test_{args.ckpt}')
    os.makedirs(out_dir, exist_ok=True)
    resize = T.Resize((cfg.trainsize, cfg.trainsize))
    rows, summary = [], {}

    for ds in DATASETS:
        root = os.path.join(args.test_path or cfg.test_path, ds)
        pairs = list_pairs(os.path.join(root, 'images'), os.path.join(root, 'masks'))
        if args.save_maps:
            os.makedirs(os.path.join(out_dir, 'maps', ds), exist_ok=True)
        per = []
        for img_p, gt_p in pairs:
            img = Image.open(img_p).convert('RGB')
            gt = binarize_gt(np.asarray(Image.open(gt_p).convert('L'))).astype(bool)
            x = NORM(T.functional.to_tensor(resize(img))).unsqueeze(0).to(device)
            logit = F.interpolate(predict_logits(model, x), size=gt.shape, mode='bilinear',
                                  align_corners=False)
            pred = normalize_prediction(torch.sigmoid(logit).cpu().numpy().squeeze())
            m = all_metrics(pred, gt)
            pb = pred >= 0.5
            r = {'dataset': ds, 'image': os.path.basename(img_p),
                 **{k: m[k] for k in ['dice', 'iou', 'wFmeasure', 'Smeasure', 'meanEm', 'MAE']},
                 'hd95': hd95(pb, gt), 'biou': boundary_iou(pb, gt),
                 'area_frac': float(gt.mean())}
            per.append(r)
            if args.save_maps:
                stem = os.path.splitext(os.path.basename(img_p))[0]
                Image.fromarray((pred * 255).astype(np.uint8)).save(
                    os.path.join(out_dir, 'maps', ds, f'{stem}.png'))
        summary[ds] = {k: float(np.mean([r[k] for r in per])) for k in KEYS}
        summary[ds]['n'] = len(per)
        rows.extend(per)
        print(f'{ds:<18}' + ' '.join(f'{k}={summary[ds][k]:.4f}' for k in KEYS), flush=True)

    with open(os.path.join(out_dir, 'per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'wrote {out_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--ckpt', default='best_val', choices=['best_val', 'final'])
    p.add_argument('--gpu', default='1')
    p.add_argument('--test_path', default=None)
    p.add_argument('--save_maps', action='store_true')
    run(p.parse_args())
