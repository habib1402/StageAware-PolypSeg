"""
Boundary precision, false-positive behaviour and image-condition subgroups. CPU only; reads the saved prediction maps.

Per image, per method (binary map at 0.5, averaged over the 3 seeds):
  dice          hard Dice
  bf_p, bf_r, bf  boundary precision / recall / F-score: a boundary pixel is correct
                if it lies within tol = 0.75 % of the image diagonal of the other
                boundary (Csurka et al., BMVC 2013)
  fp_rate       false-positive pixels / background pixels
  fp_blob       1 if any predicted component of >= 0.1 % of the image does not touch
                the ground truth (a spurious detection), else 0
Image conditions (from image + ground truth only, method-independent):
  specular      share of near-white, low-saturation pixels (V > 0.92, S < 0.18) inside
                the field of view; subgroup "with highlights" = top third
  contrast      colour distance (CIELAB) between a 7-px ring inside and a 7-px ring
                outside the polyp boundary; subgroup "low contrast" = bottom third
  size          small < 2 %, medium 2-10 %, large > 10 % of the image
  solidity      lesion area / convex-hull area; subgroup "irregular shape" = bottom third
  elong         ratio of the standard deviations along the two principal axes of the
                lesion pixels; subgroup "elongated shape" = top third
Paired Wilcoxon (ours vs each competitor) with Holm correction per metric family.

    /usr/bin/python3 failure_analysis.py --workers 4
writes results/analysis_fair/{boundary_fp_per_image.csv, boundary_fp_summary.csv}
"""
import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.stats import wilcoxon

TEST = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset')
DS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
OURS = sorted(glob.glob('runs/final_s*'))
METHODS = {'Ours': [os.path.join(r, 'test_best_val', 'maps') for r in OURS]}
for name, key in [('Polyp-PVT', 'polyppvt'), ('CTNet', 'ctnet'), ('ASGNet', 'asgnet')]:
    METHODS[name] = [f'competitors/maps/{key}_s{s}' for s in (1, 2, 3)]
OUT = 'results/analysis_fair'


def find(folder, stem):
    for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif'):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def boundary(m):
    return m & ~ndimage.binary_erosion(m, iterations=1, border_value=0)


def scores(pred, gt, tol):
    inter = (pred & gt).sum()
    dice = 2 * inter / (pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) else 1.0
    bp, bg = boundary(pred), boundary(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        bf_p = bf_r = bf = 0.0
    else:
        dg = ndimage.distance_transform_edt(~bg)
        dp = ndimage.distance_transform_edt(~bp)
        bf_p = float((dg[bp] <= tol).mean())
        bf_r = float((dp[bg] <= tol).mean())
        bf = 2 * bf_p * bf_r / (bf_p + bf_r) if bf_p + bf_r else 0.0
    bgpix = (~gt).sum()
    fp_rate = float((pred & ~gt).sum() / bgpix) if bgpix else 0.0
    lab, n = ndimage.label(pred)
    fp_blob = 0
    if n:
        sizes = ndimage.sum(np.ones_like(pred), lab, range(1, n + 1))
        hit = ndimage.maximum(gt, lab, range(1, n + 1))
        fp_blob = int(any(s >= 0.001 * pred.size and not h for s, h in zip(sizes, hit)))
    return dict(dice=float(dice), bf_p=bf_p, bf_r=bf_r, bf=float(bf), fp_rate=fp_rate, fp_blob=fp_blob)


def rgb2lab(rgb):
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def conditions(img, gt):
    a = img.astype(np.float32)
    mx, mn = a.max(-1), a.min(-1)
    v, s = mx / 255.0, np.where(mx > 0, (mx - mn) / np.maximum(mx, 1), 0)
    fov = mx > 20
    spec = float(((v > 0.92) & (s < 0.18) & fov).sum() / max(fov.sum(), 1))
    lab = rgb2lab(a)
    inner = gt & ~ndimage.binary_erosion(gt, iterations=7)
    outer = ndimage.binary_dilation(gt, iterations=7) & ~gt & fov
    contrast = float(np.linalg.norm(lab[inner].mean(0) - lab[outer].mean(0))) if inner.any() and outer.any() else np.nan
    pts = np.argwhere(gt)
    try:
        solidity = float(gt.sum() / ConvexHull(pts).volume) if len(pts) >= 10 else 1.0
    except Exception:
        solidity = 1.0
    q = pts.astype(float) - pts.mean(0)
    ev = np.linalg.eigvalsh(np.cov(q.T)) if len(pts) > 2 else np.ones(2)
    elong = float(np.sqrt(ev[1] / max(ev[0], 1e-6)))
    return dict(area=float(gt.mean()), specular=spec, contrast=contrast, solidity=solidity, elong=elong)


def job(item):
    ds, stem = item
    img = np.asarray(Image.open(find(os.path.join(TEST, ds, 'images'), stem)).convert('RGB'))
    gt = np.asarray(Image.open(find(os.path.join(TEST, ds, 'masks'), stem)).convert('L')) > 127
    if gt.sum() == 0:
        return None
    tol = 0.0075 * np.hypot(*gt.shape)
    row = dict(dataset=ds, image=stem, **conditions(img, gt))
    for m, folders in METHODS.items():
        acc = []
        for fd in folders:
            p = find(os.path.join(fd, ds), stem)
            pr = np.asarray(Image.open(p).convert('L').resize(gt.shape[::-1], Image.BILINEAR)) >= 128
            acc.append(scores(pr, gt, tol))
        for k in acc[0]:
            row[f'{m}|{k}'] = float(np.mean([x[k] for x in acc]))
    return row


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i])); adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    items = []
    for ds in DS:
        for f in sorted(os.listdir(os.path.join(TEST, ds, 'masks'))):
            items.append((ds, os.path.splitext(f)[0]))
    with Pool(a.workers) as pool:
        rows = [r for r in pool.map(job, items, chunksize=8) if r]
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'boundary_fp_per_image.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    spec_cut = np.nanpercentile([r['specular'] for r in rows], 200 / 3)
    con_cut = np.nanpercentile([r['contrast'] for r in rows], 100 / 3)
    sol_cut = np.percentile([r['solidity'] for r in rows], 100 / 3)
    elo_cut = np.percentile([r['elong'] for r in rows], 200 / 3)
    groups = {
        'All': lambda r: True,
        'Unseen (CVC-300, ColonDB, ETIS)': lambda r: r['dataset'] in ('CVC-300', 'CVC-ColonDB', 'ETIS-LaribPolypDB'),
        'Specular highlights (top third)': lambda r: r['specular'] >= spec_cut,
        'Low boundary contrast (bottom third)': lambda r: r['contrast'] <= con_cut,
        'Irregular shape (bottom third solidity)': lambda r: r['solidity'] <= sol_cut,
        'Elongated shape (top third)': lambda r: r['elong'] >= elo_cut,
        'Small (<2%)': lambda r: r['area'] < 0.02,
        'Medium (2-10%)': lambda r: 0.02 <= r['area'] < 0.10,
        'Large (>10%)': lambda r: r['area'] >= 0.10,
    }
    metrics = ['dice', 'bf', 'bf_p', 'bf_r', 'fp_rate', 'fp_blob']
    comps = ['Polyp-PVT', 'CTNet', 'ASGNet']
    out = []
    for g, fn in groups.items():
        sub = [r for r in rows if fn(r)]
        for met in metrics:
            row = {'group': g, 'n': len(sub), 'metric': met}
            x = np.array([r[f'Ours|{met}'] for r in sub])
            row['Ours'] = round(float(x.mean()), 4)
            for c in comps:
                y = np.array([r[f'{c}|{met}'] for r in sub])
                row[c] = round(float(y.mean()), 4)
                try:
                    row[f'p_{c}'] = float(wilcoxon(x, y).pvalue)
                except ValueError:
                    row[f'p_{c}'] = 1.0
            out.append(row)
    # Holm within each metric, over groups x competitors
    for met in metrics:
        rs = [r for r in out if r['metric'] == met]
        ps = [r[f'p_{c}'] for r in rs for c in comps]
        adj = holm(ps)
        for i, r in enumerate(rs):
            for j, c in enumerate(comps):
                r[f'pholm_{c}'] = float(adj[i * len(comps) + j])
    with open(os.path.join(OUT, 'boundary_fp_summary.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print(f'specular cut {spec_cut:.4f}, contrast cut {con_cut:.2f}, n={len(rows)}')
    star = lambda p: '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < .05 else ''
    for r in out:
        print(f"{r['group'][:34]:<34} n={r['n']:<4} {r['metric']:<8} Ours {r['Ours']:.4f} | " +
              ' '.join(f"{c} {r[c]:.4f}{star(r['pholm_' + c])}" for c in comps))


if __name__ == '__main__':
    main()
