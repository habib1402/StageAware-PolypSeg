"""
Aggregate the ablation log into mean +- std over seeds.

Usage:
    python3 aggregate.py                          # every tag, both criteria
    python3 aggregate.py --tag step1_baseline
    python3 aggregate.py --criterion best_val --latex
"""

import argparse
import csv
from collections import defaultdict

from utils.ablation_log import DATASETS

COLS = [f'{d}_dice' for d in DATASETS] + ['mDice', 'mIoU']


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def mean_std(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    return m, var ** 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--log', default='./results/ablation_log.csv')
    p.add_argument('--tag', default=None)
    p.add_argument('--criterion', default=None)
    p.add_argument('--latex', action='store_true')
    a = p.parse_args()

    rows = load(a.log)
    if a.tag:
        rows = [r for r in rows if r['tag'] == a.tag]
    if a.criterion:
        rows = [r for r in rows if r['criterion'] == a.criterion]
    if not rows:
        print('no matching rows')
        return

    groups = defaultdict(list)
    for r in rows:
        groups[(r['step'], r['tag'], r['criterion'])].append(r)

    header = ['step', 'tag', 'criterion', 'seeds'] + COLS
    print('  '.join(f'{h:>18}' if h in COLS else f'{h:<16}' for h in header))

    for key in sorted(groups):
        g = groups[key]
        seeds = sorted({int(r['seed']) for r in g})
        cells = []
        for c in COLS:
            m, s = mean_std([float(r[c]) for r in g])
            cells.append(f'{m:.4f}+-{s:.4f}')
        print('  '.join([f'{key[0]:<16}', f'{key[1]:<16}', f'{key[2]:<16}',
                         f'{str(seeds):<16}'] + [f'{c:>18}' for c in cells]))

    if a.latex:
        print('\n% LaTeX')
        for key in sorted(groups):
            g = groups[key]
            cells = []
            for c in COLS:
                m, s = mean_std([float(r[c]) for r in g])
                cells.append(f'{m:.3f}$\\pm${s:.3f}')
            print(f'{key[1]} ({key[2]}) & ' + ' & '.join(cells) + r' \\')


if __name__ == '__main__':
    main()
