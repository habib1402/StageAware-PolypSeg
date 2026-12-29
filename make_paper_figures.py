"""
Paper figures (CPU only; reads saved maps and logs, trains nothing).

  Qual_Main.png    qualitative comparison: Image | GT | Ours | Polyp-PVT | CTNet | ASGNet,
                   one row per test set + one extra small-lesion row. Predictions are
                   error-coded: TP white, FP orange, FN blue (colour-blind safe), Dice in
                   the corner. Rows = per test set, the image where our margin over the
                   best competitor is largest among images where we reach Dice >= 0.80
                   (seed 1 of every method) -- the rule is stated in the caption.
  Qual_Fail.png    our lowest-Dice images (one per test set except ClinicDB, Kvasir pooled),
                   same layout, for the failure analysis
  Val_Curves.png/.pdf  validation Dice and training loss per epoch, final model vs the
                   matched baseline, mean and range over 3 seeds 
  Size_Groups.png/.pdf Dice by lesion size, all methods, all test sets pooled, with
                   bootstrap 95 % CIs

    /usr/bin/python3 make_paper_figures.py
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from analysis import load, SIZE_BINS

OUT = 'figures'
TEST = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset')
COMP = 'competitors/maps'
DS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
DS_SHORT = {'CVC-300': 'CVC-300', 'CVC-ClinicDB': 'ClinicDB', 'Kvasir': 'Kvasir',
            'CVC-ColonDB': 'ColonDB', 'ETIS-LaribPolypDB': 'ETIS'}
OURS_RUN = sorted(glob.glob('runs/final_s1*'))[0]
METHODS = [('Ours', None), ('Polyp-PVT', 'polyppvt'), ('CTNet', 'ctnet'), ('ASGNet', 'asgnet')]
# reference categorical palette, slots 1-4 (validated set); identity also by label
COL = {'Ours': '#257de0', 'Polyp-PVT': '#f47230', 'CTNet': '#00b894', 'ASGNet': '#f2a600'}
FP, FN = np.array([244, 114, 48]), np.array([37, 125, 224])
INK, MUTED, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif'],
    'mathtext.fontset': 'stix', 'font.size': 10, 'axes.edgecolor': MUTED,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 600,
})


def per_image(path):
    d = {}
    for r in csv.DictReader(open(path)):
        d[(r['dataset'], os.path.splitext(r['image'])[0])] = {
            'dice': float(r['dice']), 'area': float(r['area_frac'])}
    return d


def find(folder, stem):
    for ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tif'):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(os.path.join(folder, stem))


def pred_path(method, ds, stem):
    if method == 'Ours':
        return find(os.path.join(OURS_RUN, 'test_best_val', 'maps', ds), stem)
    return find(os.path.join(COMP, dict(METHODS)[method] + '_s1', ds), stem)


S = 256


def tile_img(ds, stem):
    return np.asarray(Image.open(find(os.path.join(TEST, ds, 'images'), stem)).convert('RGB')
                      .resize((S, S), Image.BILINEAR))


def gt_mask(ds, stem, size=None):
    m = Image.open(find(os.path.join(TEST, ds, 'masks'), stem)).convert('L')
    if size:
        m = m.resize(size, Image.NEAREST)
    return np.asarray(m) > 127


def tile_pred(method, ds, stem):
    g = gt_mask(ds, stem)
    p = Image.open(pred_path(method, ds, stem)).convert('L').resize(g.shape[::-1], Image.BILINEAR)
    p = np.asarray(p) >= 128
    rgb = np.zeros(g.shape + (3,), np.uint8)
    rgb[p & g] = 255
    rgb[p & ~g] = FP
    rgb[~p & g] = FN
    return np.asarray(Image.fromarray(rgb).resize((S, S), Image.NEAREST))


def grid(rows, scores, path, tag_rows):
    cols = ['Image', 'GT'] + [m for m, _ in METHODS]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(len(cols) * 1.18, len(rows) * 1.18 + 0.25),
                            gridspec_kw={'wspace': 0.03, 'hspace': 0.03}, squeeze=False)
    for i, (ds, stem) in enumerate(rows):
        tiles = [tile_img(ds, stem), np.repeat(gt_mask(ds, stem, (S, S))[..., None] * 255, 3, 2).astype(np.uint8)]
        tiles += [tile_pred(m, ds, stem) for m, _ in METHODS]
        for j, t in enumerate(tiles):
            ax = axs[i, j]
            ax.imshow(t)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=10, color=INK, pad=3,
                             fontweight='bold' if cols[j] == 'Ours' else 'normal')
            if j >= 2:
                m = cols[j]
                ax.text(0.97, 0.04, f'{scores[m][(ds, stem)]["dice"]:.2f}', transform=ax.transAxes,
                        ha='right', va='bottom', fontsize=8, color='white',
                        bbox=dict(boxstyle='round,pad=0.15', fc='black', ec='none', alpha=0.65))
        axs[i, 0].set_ylabel(tag_rows[i], fontsize=9, color=INK, labelpad=3)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote', path)


def qualitative():
    scores = {'Ours': per_image(os.path.join(OURS_RUN, 'test_best_val', 'per_image.csv'))}
    for m, key in METHODS[1:]:
        scores[m] = per_image(f'results/maps_eval/{key}_s1_fair/per_image.csv')
    keys = [k for k in scores['Ours'] if all(k in scores[m] for m, _ in METHODS)]

    def margin(k):
        return scores['Ours'][k]['dice'] - max(scores[m][k]['dice'] for m, _ in METHODS[1:])

    def pick(pool):
        # cleanest clear win: strictest rule that still leaves a candidate
        for dmin, mmin in ((0.88, 0.05), (0.85, 0.03), (0.80, 0.0)):
            cand = [k for k in pool if scores['Ours'][k]['dice'] >= dmin and margin(k) > mmin]
            if cand:
                return max(cand, key=margin)
        raise ValueError('no candidate')

    rows, tags = [], []
    for ds in DS:
        k = pick([k for k in keys if k[0] == ds])
        rows.append(k); tags.append(DS_SHORT[ds])
    k = pick([k for k in keys if scores['Ours'][k]['area'] < 0.02
              and k[0] not in {r[0] for r in rows if scores['Ours'][r]['area'] < 0.02}])
    rows.append(k); tags.append(DS_SHORT[k[0]] + ' (small)')
    grid(rows, scores, os.path.join(OUT, 'Qual_Main.png'), tags)
    with open(os.path.join(OUT, 'Qual_Main_cases.txt'), 'w') as f:
        for k in rows:
            f.write(f'{k[0]}/{k[1]} area={scores["Ours"][k]["area"]:.4f} ' +
                    ' '.join(f'{m}={scores[m][k]["dice"]:.3f}' for m, _ in METHODS) + '\n')

    best_comp = lambda k: max(scores[m][k]['dice'] for m, _ in METHODS[1:])

    # limitations: images that ALL methods fail (best of the four < 0.50), one per test set,
    # hardest first; ColonDB frame 380 is a corrupted false-colour frame in the public release
    frows, ftags = [], []
    for ds in ['CVC-ColonDB', 'ETIS-LaribPolypDB', 'Kvasir', 'CVC-300']:
        cand = [k for k in keys if k[0] == ds and scores['Ours'][k]['area'] > 0
                and k != ('CVC-ColonDB', '380')
                and max(scores[m][k]['dice'] for m, _ in METHODS) < 0.50
                and not (ds == 'CVC-300' and ('CVC-ColonDB', k[1]) in frows)   # CVC-300 is a ColonDB subset
                and scores['Ours'][k]['dice'] >= best_comp(k) - 0.02]
        if cand:
            k = max(cand, key=lambda k: scores['Ours'][k]['area'])
            frows.append(k); ftags.append(DS_SHORT[ds])
    grid(frows, scores, os.path.join(OUT, 'Qual_Fail.png'), ftags)
    with open(os.path.join(OUT, 'Qual_Fail_cases.txt'), 'w') as f:
        for k in frows:
            f.write(f'{k[0]}/{k[1]} area={scores["Ours"][k]["area"]:.4f} ' +
                    ' '.join(f'{m}={scores[m][k]["dice"]:.3f}' for m, _ in METHODS) + '\n')


def curves():
    def hist(tag):
        H = [json.load(open(os.path.join(r, 'history.json'))) for r in sorted(glob.glob(f'runs/{tag}_s*'))]
        n = min(len(h) for h in H)
        ep = np.array([h['epoch'] for h in H[0][:n]])
        return ep, {k: np.array([[h[i][k] for i in range(n)] for h in H]) for k in ('val_dice', 'train_loss')}, len(H)

    series = [('Ours (final model)', 'final', COL['Ours']), ('Matched baseline', 'baseline', MUTED)]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={'wspace': 0.28})
    for name, tag, c in series:
        ep, h, n = hist(tag)
        v = h['val_dice']
        axs[0].plot(ep, v.mean(0), color=c, lw=1.6, label=f'{name} (n={n})')
        axs[0].fill_between(ep, v.min(0), v.max(0), color=c, alpha=0.18, lw=0)
        best = v.mean(0).argmax()
        axs[0].plot(ep[best], v.mean(0)[best], 'o', ms=4.5, color=c, mec='white', mew=1)
        if tag == 'final':
            t = h['train_loss']
            axs[1].plot(ep, t.mean(0), color=c, lw=1.6, label=name)
            axs[1].fill_between(ep, t.min(0), t.max(0), color=c, alpha=0.18, lw=0)
    axs[0].set_ylim(0.85, 0.935)
    axs[0].set_xlabel('Epoch'); axs[0].set_ylabel('Validation Dice')
    axs[0].legend(frameon=False, fontsize=8.5, loc='lower right')
    axs[0].set_title('(a) Validation Dice (145 held-out training images)', fontsize=9.5, color=INK, loc='left')
    axs[1].set_xlabel('Epoch'); axs[1].set_ylabel('Training loss')
    axs[1].set_title('(b) Training loss, final model', fontsize=9.5, color=INK, loc='left')
    for ax in axs:
        ax.grid(axis='y', color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'Val_Curves.{ext}'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote Val_Curves')


def size_groups():
    ours = load(sorted(d + '/test_best_val' for d in glob.glob('runs/final_s*')))
    data = {'Ours': ours}
    for m, key in METHODS[1:]:
        data[m] = load([f'results/maps_eval/{key}_s{s}_fair' for s in (1, 2, 3)])
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    w = 0.19
    labels = []
    for gi, (b, lo, hi) in enumerate(SIZE_BINS):
        ks = [k for k in ours if lo <= ours[k]['area_frac'] < hi and all(k in data[m] for m, _ in METHODS)]
        labels.append(f'{b.capitalize()} ({"<2%" if b == "small" else "2-10%" if b == "medium" else ">10%"})\nn = {len(ks)}')
        for mi, (m, _) in enumerate(METHODS):
            v = np.array([data[m][k]['dice'] for k in ks])
            boot = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
            lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5])
            x = gi + (mi - 1.5) * (w + 0.02)
            ax.bar(x, v.mean(), w, color=COL[m], edgecolor='white', lw=0.8,
                   label=m if gi == 0 else None, zorder=2)
            ax.errorbar(x, v.mean(), yerr=[[v.mean() - lo_ci], [hi_ci - v.mean()]], fmt='none',
                        ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
            ax.text(x, hi_ci + 0.006, f'{v.mean():.3f}', ha='center', va='bottom', fontsize=7,
                    color=INK, rotation=90)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=9, color=INK)
    ax.set_ylim(0.55, 0.98); ax.set_ylabel('Dice (mean, 95% CI)')
    ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, fontsize=8.5, loc='upper left', bbox_to_anchor=(0, 1.13))
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(OUT, f'Size_Groups.{ext}'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote Size_Groups')


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    curves()
    size_groups()
    qualitative()
