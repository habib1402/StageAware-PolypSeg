"""
Near-duplicate check between the 1,450 training images and every test set.

For each test image, finds its most similar training image using two signals:
  * 64-bit difference hash (dHash), Hamming distance (0 = identical layout)
  * Pearson correlation of 32x32 grayscale thumbnails
A pair counts as a near-duplicate if thumbnail correlation >= 0.98. dHash is
recorded but not used: on dark, low-texture endoscopy frames it matches unrelated
scenes (e.g. ColonDB, which is absent from training, had 103 frames at Hamming <= 4).
Threshold verified by eye: ClinicDB 171 vs train 170 (0.983) is an adjacent video
frame; the closest ColonDB pair (0.932) shows different scenes.
For CVC-ClinicDB, whose filenames are frame indices, the number of test frames with
an adjacent training frame (index +-1) is also reported.
Writes results/leakage_pairs.csv (one row per test image) and a summary.
"""

import csv
import glob
import json
import os

import numpy as np
from PIL import Image

ROOT = os.environ.get('POLYP_DATA', 'data')
TESTS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']


def feats(path):
    g = Image.open(path).convert('L')
    d = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.float32)
    dh = (d[:, 1:] > d[:, :-1]).ravel()
    t = np.asarray(g.resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    t = (t - t.mean()) / (t.std() + 1e-6)
    return dh, t


def load(folder):
    files = sorted(glob.glob(os.path.join(folder, '*')))
    hs, ts = zip(*[feats(f) for f in files])
    return files, np.stack(hs), np.stack(ts)


def main():
    tr_files, tr_h, tr_t = load(os.path.join(ROOT, 'TrainDataset', 'images'))
    rows, summary = [], {}
    for ds in TESTS:
        files, h, t = load(os.path.join(ROOT, 'TestDataset', ds, 'images'))
        ham = (h[:, None, :] != tr_h[None, :, :]).sum(-1)
        cor = t @ tr_t.T / t.shape[1]
        n_dup = 0
        for i, f in enumerate(files):
            j_h, j_c = int(ham[i].argmin()), int(cor[i].argmax())
            dup = cor[i, j_c] >= 0.98
            n_dup += dup
            rows.append({'dataset': ds, 'test_image': os.path.basename(f),
                         'min_hamming': int(ham[i, j_h]),
                         'nearest_by_hash': os.path.basename(tr_files[j_h]),
                         'max_corr': round(float(cor[i, j_c]), 4),
                         'nearest_by_corr': os.path.basename(tr_files[j_c]),
                         'near_duplicate': int(dup)})
        summary[ds] = {'n': len(files), 'near_duplicates': int(n_dup),
                       'median_min_hamming': float(np.median(ham.min(1))),
                       'median_max_corr': round(float(np.median(cor.max(1))), 4)}
        if ds == 'CVC-ClinicDB':
            tr_ids = {int(os.path.splitext(os.path.basename(x))[0]) for x in tr_files
                      if os.path.splitext(os.path.basename(x))[0].isdigit()}
            ids = [int(os.path.splitext(os.path.basename(x))[0]) for x in files]
            summary[ds]['adjacent_training_frame'] = sum(
                (k - 1 in tr_ids) or (k + 1 in tr_ids) for k in ids)
        print(ds, summary[ds], flush=True)
    os.makedirs('results', exist_ok=True)
    with open('results/leakage_pairs.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open('results/leakage_summary.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
