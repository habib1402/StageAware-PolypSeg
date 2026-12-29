"""
Paired significance per lesion-size group, all five test sets pooled.

Per-image Dice averaged over the 3 seeds of each method (analysis.load); size groups from
the ground-truth area fraction (small < 2 %, medium 2-10 %, large > 10 %). For each group
x competitor: mean difference, paired bootstrap 95 % CI, Wilcoxon signed-rank p, Holm
correction over all 9 tests, wins/ties/losses.

    /usr/bin/python3 size_significance.py
"""
import csv
import glob
import os

import numpy as np
from scipy.stats import wilcoxon

from analysis import SIZE_BINS, boot_ci, holm, load

OUT = 'results/analysis_fair'
ours = load(sorted(d + '/test_best_val' for d in glob.glob('runs/final_s*')))
comps = {name: load([f'results/maps_eval/{m}_s{s}_fair' for s in (1, 2, 3)])
         for name, m in [('Polyp-PVT', 'polyppvt'), ('CTNet', 'ctnet'), ('ASGNet', 'asgnet')]}

rows = []
for b, lo, hi in SIZE_BINS:
    for c, cd in comps.items():
        ks = sorted(k for k in ours if k in cd and lo <= ours[k]['area_frac'] < hi)
        x = np.array([ours[k]['dice'] for k in ks])
        y = np.array([cd[k]['dice'] for k in ks])
        d = x - y
        ci = boot_ci(d)
        rows.append({'size': b, 'competitor': c, 'n': len(ks), 'ours': round(x.mean(), 4),
                     'theirs': round(y.mean(), 4), 'diff': round(d.mean(), 4),
                     'ci_lo': round(ci[0], 4), 'ci_hi': round(ci[1], 4),
                     'p_wilcoxon': float(wilcoxon(x, y).pvalue),
                     'wins': int((d > 1e-4).sum()), 'ties': int((abs(d) <= 1e-4).sum()),
                     'losses': int((d < -1e-4).sum())})
for r, p in zip(rows, holm(np.array([r['p_wilcoxon'] for r in rows]))):
    r['p_holm'] = float(p)

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, 'size_significance.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    p = r['p_holm']
    star = '***' if p < 1e-3 else '**' if p < 1e-2 else '*' if p < 0.05 else 'n.s.'
    print(f"{r['size']:<7} n={r['n']:<4} vs {r['competitor']:<10} {r['ours']:.3f} vs {r['theirs']:.3f}  "
          f"diff {r['diff']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  "
          f"p_holm {p:.3g} {star}  W/T/L {r['wins']}/{r['ties']}/{r['losses']}")
