"""
Robustness to orientation and input resolution, CPU or GPU, inference only.

For each run: every test image (and its mask) is rotated by each angle (same transform,
black fill, no expansion; the endoscope frame is already black outside the field of view),
or fed at each input size; soft Dice is computed exactly as in Test.py (min-max normalised
map vs. binary mask at native size).

    python3 robustness.py --runs runs/final_s1* [runs/no_sca_s1*] --threads 4
writes results/robustness/<run>.csv  (setting, dataset, n, dice)
"""
import argparse
import csv
import os
import sys

for i, a in enumerate(sys.argv):
    if a == '--gpu' and i + 1 < len(sys.argv):
        os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402

from Test import load_run, NORM  # noqa: E402
from utils.ablation_log import DATASETS  # noqa: E402
from utils.evaluate import list_pairs, predict_logits  # noqa: E402
from utils.metrics import _soft_scores, binarize_gt, normalize_prediction  # noqa: E402

ANGLES = [0, 15, 30, 45, 60, 90]
SIZES = [256, 288, 352, 416, 480]
TEST = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset')


@torch.no_grad()
def evaluate(model, device, angle=0, size=352):
    res = {}
    tf = T.Resize((size, size))
    for ds in DATASETS:
        pairs = list_pairs(os.path.join(TEST, ds, 'images'), os.path.join(TEST, ds, 'masks'))
        d = []
        for img_p, gt_p in pairs:
            img = Image.open(img_p).convert('RGB')
            gtim = Image.open(gt_p).convert('L')
            if angle:
                img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
                gtim = gtim.rotate(angle, resample=Image.NEAREST, fillcolor=0)
            gt = binarize_gt(np.asarray(gtim)).astype(bool)
            if gt.sum() == 0:          # polyp rotated out of the frame
                continue
            x = NORM(T.functional.to_tensor(tf(img))).unsqueeze(0).to(device)
            logit = F.interpolate(predict_logits(model, x), size=gt.shape, mode='bilinear',
                                  align_corners=False)
            pred = normalize_prediction(torch.sigmoid(logit).cpu().numpy().squeeze())
            d.append(_soft_scores(pred, gt.astype(np.float32))[0])
        res[ds] = (len(d), float(np.mean(d)))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--gpu', default=None)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    device = 'cuda' if (a.gpu is not None and torch.cuda.is_available()) else 'cpu'
    os.makedirs('results/robustness', exist_ok=True)
    for run in a.runs:
        model, _ = load_run(run, 'best_val', device)
        out = os.path.join('results/robustness', os.path.basename(run.rstrip('/')) + '.csv')
        done = set()
        if os.path.exists(out):
            done = {r['setting'] for r in csv.DictReader(open(out))}
        settings = [(f'rot{ang}', ang, 352) for ang in ANGLES] + [(f'size{s}', 0, s) for s in SIZES if s != 352]
        for name, ang, s in settings:
            if name in done:
                continue
            r = evaluate(model, device, ang, s)
            new = not os.path.exists(out)
            with open(out, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['setting', 'dataset', 'n', 'dice'])
                for ds, (n, dice) in r.items():
                    w.writerow([name, ds, n, f'{dice:.5f}'])
            print(run, name, ' '.join(f'{ds[:8]}={v[1]:.3f}' for ds, v in r.items()),
                  f'mean={np.mean([v[1] for v in r.values()]):.4f}', flush=True)


if __name__ == '__main__':
    main()
