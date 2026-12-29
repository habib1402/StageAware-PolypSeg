"""
Fig. 1 and feature-map figure. CPU only.

Qual_1.png       the five challenges, TRAINING images only, ground-truth contour drawn,
                 no model output: small lesion, large lesion, low boundary contrast,
                 specular highlights, irregular (non-convex) shape. Each panel is the most
                 extreme training image for its property (rule printed to Qual_1_cases.txt).
Feature_Maps.png for test images: image + GT contour | input to BFE | BFE update (out - in) |
                 input to SCA | SCA update | edge head (X1 branch) | prediction.
                 Feature maps = channel-mean of |activation|, min-max scaled per map.

    /usr/bin/python3 make_fig1_features.py
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from scipy import ndimage

from Test import load_run, NORM
from failure_analysis import conditions, find

torch.set_num_threads(4)
OUT = 'figures'
TRAIN = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TrainDataset')
TEST = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset')
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif'],
                     'font.size': 10, 'savefig.dpi': 600})
CONTOUR = np.array([242, 166, 0])        # palette slot 4 (yellow): visible on mucosa
S = 288


def contour_overlay(img, gt, width=3):
    img = np.asarray(Image.fromarray(img).resize((S, S), Image.BILINEAR)).copy()
    g = np.asarray(Image.fromarray(gt.astype(np.uint8) * 255).resize((S, S), Image.NEAREST)) > 127
    ring = g & ~ndimage.binary_erosion(g, iterations=width)
    img[ring] = CONTOUR
    return img


def solidity(gt):
    from scipy.spatial import ConvexHull
    pts = np.argwhere(boundary_px(gt))
    if len(pts) < 10:
        return 1.0
    try:
        return float(gt.sum() / ConvexHull(pts).volume)
    except Exception:
        return 1.0


def boundary_px(m):
    return m & ~ndimage.binary_erosion(m)


def fig1():
    names = sorted(os.listdir(os.path.join(TRAIN, 'masks')))
    rows = []
    for n in names:
        stem = os.path.splitext(n)[0]
        img = np.asarray(Image.open(find(os.path.join(TRAIN, 'images'), stem)).convert('RGB'))
        gt = np.asarray(Image.open(os.path.join(TRAIN, 'masks', n)).convert('L')) > 127
        if gt.sum() == 0:
            continue
        lab, k = ndimage.label(gt)
        c = conditions(img, gt)
        h, w = gt.shape
        corner = img[int(0.65 * h):, :int(0.35 * w)].max(-1) < 15     # Kvasir's black overlay box
        c.update(stem=stem, ncomp=k, solidity=solidity(gt) if k == 1 else 1.0,
                 box=float(corner.mean()))
        rows.append(c)
    single = [r for r in rows if r['ncomp'] == 1 and r['box'] < 0.3]
    picks = [
        ('(a) Small\nlesion', min(single, key=lambda r: r['area'] if r['area'] > 0.004 else 9)),
        ('(b) Large\nlesion', max(single, key=lambda r: r['area'])),
        ('(c) Low boundary\ncontrast', min([r for r in single if 0.03 < r['area'] < 0.3],
                                          key=lambda r: r['contrast'])),
        ('(d) Specular\nhighlights', max([r for r in single if 0.03 < r['area'] < 0.3],
                                        key=lambda r: r['specular'])),
        ('(e) Irregular\nshape', min([r for r in single if 0.03 < r['area'] < 0.3],
                                    key=lambda r: r['solidity'])),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(5 * 1.45, 2.0), gridspec_kw={'wspace': 0.04})
    with open(os.path.join(OUT, 'Qual_1_cases.txt'), 'w') as f:
        for ax, (title, r) in zip(axs, picks):
            img = np.asarray(Image.open(find(os.path.join(TRAIN, 'images'), r['stem'])).convert('RGB'))
            gt = np.asarray(Image.open(find(os.path.join(TRAIN, 'masks'), r['stem'])).convert('L')) > 127
            ax.imshow(contour_overlay(img, gt))
            ax.set_title(title, fontsize=9.5, pad=3)
            ax.axis('off')
            f.write(f"{title}: {r['stem']} area={r['area']:.4f} contrast={r['contrast']:.1f} "
                    f"specular={r['specular']:.4f} solidity={r['solidity']:.3f}\n")
    fig.savefig(os.path.join(OUT, 'Qual_1.png'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote Qual_1.png')


@torch.no_grad()
def features():
    run = sorted(glob.glob('runs/final_s1*'))[0]
    model, cfg = load_run(run, 'best_val', 'cpu')
    store = {}

    def hook(name):
        def f(mod, inp, out):
            store[name + '_in'] = inp[0].detach()
            store[name + '_out'] = out.detach()
        return f
    model.prior2.register_forward_hook(hook('bfe'))
    model.prior3.register_forward_hook(hook('sca'))
    cases = [('CVC-ColonDB', '325'), ('ETIS-LaribPolypDB', '102'), ('CVC-300', '152'), ('Kvasir', 'cju2yi9tz8vky0801yqip0xyl')]
    cols = ['Image / GT', 'Input to BFE', 'BFE update', 'Input to SCA', 'SCA update', 'Edge head', 'Prediction']
    fig, axs = plt.subplots(len(cases), len(cols), figsize=(len(cols) * 1.12, len(cases) * 1.12 + 0.2),
                            gridspec_kw={'wspace': 0.03, 'hspace': 0.03}, squeeze=False)
    tf = T.Resize((cfg.trainsize, cfg.trainsize))

    def fmap(t):
        m = t.abs().mean(1, keepdim=True)
        m = F.interpolate(m, size=(S, S), mode='bilinear', align_corners=False)[0, 0].numpy()
        lo, hi = np.percentile(m, [1, 99.5])          # robust scaling (border pixels excluded)
        return np.clip((m - lo) / (hi - lo + 1e-8), 0, 1)

    for i, (ds, stem) in enumerate(cases):
        img = Image.open(find(os.path.join(TEST, ds, 'images'), stem)).convert('RGB')
        gt = np.asarray(Image.open(find(os.path.join(TEST, ds, 'masks'), stem)).convert('L')) > 127
        out = model(NORM(T.functional.to_tensor(tf(img))).unsqueeze(0))
        pred = torch.sigmoid(F.interpolate(out[0], size=(S, S), mode='bilinear', align_corners=False))[0, 0].numpy()
        edge = torch.sigmoid(F.interpolate(out[-1], size=(S, S), mode='bilinear', align_corners=False))[0, 0].numpy()
        # module update = output - input = gamma * branch(x): what the module adds to the stream
        panels = [contour_overlay(np.asarray(img), gt), fmap(store['bfe_in']),
                  fmap(store['bfe_out'] - store['bfe_in']), fmap(store['sca_in']),
                  fmap(store['sca_out'] - store['sca_in']), edge, pred]
        for j, p in enumerate(panels):
            ax = axs[i, j]
            ax.imshow(p, cmap=None if j == 0 else ('gray' if j == 6 else 'viridis'), vmin=None if j == 0 else 0,
                      vmax=None if j == 0 else 1)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=9, pad=3)
        axs[i, 0].set_ylabel({'CVC-ColonDB': 'ColonDB', 'ETIS-LaribPolypDB': 'ETIS', 'CVC-300': 'CVC-300',
                              'Kvasir': 'Kvasir'}[ds], fontsize=9)
    fig.savefig(os.path.join(OUT, 'Feature_Maps.png'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('wrote Feature_Maps.png')


if __name__ == '__main__':
    fig1()
    features()
