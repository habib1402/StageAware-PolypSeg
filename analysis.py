"""
Paired statistics of our model against the retrained competitors.

    python3 analysis.py --ours results/maps_eval/<ours_s1> [<ours_s2> ...] \
                        --competitors ASGNet CTNet PolypPVT ...

Inputs are per_image.csv files written by eval_maps.py / Test.py. With several
'ours' folders (one per seed), the per-image score is the mean over seeds.

Outputs (results/analysis/):
  significance.csv  per dataset x competitor: mean Dice of both, mean difference,
                    95 % paired bootstrap CI (10,000 resamples), Wilcoxon
                    signed-rank p-value, Holm-corrected p, wins/ties/losses
  by_size.csv       Dice / BIoU / HD95 per lesion-size group (fraction of image
                    area: small < 2 %, medium 2-10 %, large > 10 %), every method
"""

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from utils.ablation_log import DATASETS

COMP_EVAL = 'results/maps_eval'
SIZE_BINS = [('small', 0.0, 0.02), ('medium', 0.02, 0.10), ('large', 0.10, 1.01)]


def load(folders):
    acc = defaultdict(lambda: defaultdict(list))
    for f in folders:
        with open(os.path.join(f, 'per_image.csv')) as fh:
            for r in csv.DictReader(fh):
                key = (r['dataset'], os.path.splitext(r['image'])[0])
                for k, v in r.items():
                    if k not in ('dataset', 'image'):
                        acc[key][k].append(float(v))
    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in acc.items()}


def boot_ci(diff, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n, len(diff)))
    means = diff[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ours', nargs='+', required=True)
    p.add_argument('--competitors', nargs='+', required=True,
                   help='NAME (folder in results/maps_eval) or NAME=dir1,dir2,... for several seeds')
    p.add_argument('--metric', default='dice')
    p.add_argument('--out', default='results/analysis')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ours = load(a.ours)
    comps = {}
    for c in a.competitors:          # NAME, or NAME=dir1,dir2,... (several seeds, averaged per image)
        name, _, dirs = c.partition('=')
        dirs = dirs.split(',') if dirs else [name]
        comps[name] = load([d if os.path.isdir(d) else os.path.join(COMP_EVAL, d) for d in dirs])

    sig = []
    for c, cd in comps.items():
        for ds in DATASETS:
            keys = sorted(k for k in ours if k[0] == ds and k in cd)
            if not keys:
                continue
            x = np.array([ours[k][a.metric] for k in keys])
            y = np.array([cd[k][a.metric] for k in keys])
            d = x - y
            lo, hi = boot_ci(d)
            try:
                pv = float(wilcoxon(x, y, zero_method='wilcox').pvalue)
            except ValueError:
                pv = 1.0
            sig.append({'competitor': c, 'dataset': ds, 'n': len(keys),
                        'ours': round(x.mean(), 4), 'theirs': round(y.mean(), 4),
                        'diff': round(d.mean(), 4), 'ci_lo': round(lo, 4), 'ci_hi': round(hi, 4),
                        'p_wilcoxon': pv, 'wins': int((d > 1e-4).sum()),
                        'ties': int((abs(d) <= 1e-4).sum()), 'losses': int((d < -1e-4).sum())})
    for r, ph in zip(sig, holm(np.array([r['p_wilcoxon'] for r in sig]))):
        r['p_holm'] = float(ph)
    with open(os.path.join(a.out, 'significance.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sig[0].keys()))
        w.writeheader()
        w.writerows(sig)

    methods = {'Ours': ours, **comps}
    size_rows = []
    for name, md in methods.items():
        for ds in DATASETS + ['ALL']:
            for b, lo, hi in SIZE_BINS:
                ks = [k for k in ours if (ds == 'ALL' or k[0] == ds) and k in md
                      and lo <= ours[k]['area_frac'] < hi]
                if not ks:
                    continue
                size_rows.append({'method': name, 'dataset': ds, 'size': b, 'n': len(ks),
                                  'dice': round(np.mean([md[k]['dice'] for k in ks]), 4),
                                  'biou': round(np.mean([md[k]['biou'] for k in ks]), 4),
                                  'hd95': round(np.mean([md[k]['hd95'] for k in ks]), 2)})
    with open(os.path.join(a.out, 'by_size.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(size_rows[0].keys()))
        w.writeheader()
        w.writerows(size_rows)

    print(f'{"competitor":<12}{"dataset":<18}{"diff":>8}{"95% CI":>18}{"p_holm":>10}')
    for r in sig:
        print(f'{r["competitor"]:<12}{r["dataset"]:<18}{r["diff"]:>8.4f}'
              f'{"[%.4f, %.4f]" % (r["ci_lo"], r["ci_hi"]):>18}{r["p_holm"]:>10.3g}')


if __name__ == '__main__':
    main()
