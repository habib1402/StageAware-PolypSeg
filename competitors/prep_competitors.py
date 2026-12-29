"""
Prepares the controlled re-training of competitors under the paper's protocol.

1. split/train, split/val : the same 1,305 / 145 source-stratified split used for
   our model (utils.split.make_split, split_seed 42, val_frac 0.1), as folders of
   symlinks, so each competitor's own folder-based dataloader is used unchanged.
2. split/train/edges      : ASGNet edge labels, generated with the repository's own
   recipe (ASGNet_26_TCSVT/utils/edge_util.py: distance transform, sqrt, >2 -> body,
   edge = mask - body, 3x3 blur), from our training masks.
3. pretrained_pth/mit_b3.pth : MiT-B3 ImageNet weights (HuggingFace nvidia/mit-b3)
   renamed to the key layout of CTNet/model/MIT.py (SegFormer / mmseg naming).

Run once, from this folder:  python3 prep_competitors.py
"""

import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CMES = os.path.join(HERE, '..')
ROOT = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TrainDataset')


def make_split_dirs():
    sys.path.insert(0, CMES)
    from utils.split import make_split
    sys.path.pop(0)
    tr, va = make_split(os.path.join(ROOT, 'images'), os.path.join(ROOT, 'masks'),
                        val_frac=0.1, split_seed=42,
                        manifest_path=os.path.join(HERE, 'split', 'split_manifest.json'))
    for name, pairs in (('train', tr), ('val', va)):
        for sub in ('images', 'masks'):
            os.makedirs(os.path.join(HERE, 'split', name, sub), exist_ok=True)
        for img, msk in pairs:
            for src, sub in ((img, 'images'), (msk, 'masks')):
                dst = os.path.join(HERE, 'split', name, sub, os.path.basename(src))
                if not os.path.lexists(dst):
                    os.symlink(src, dst)
        print(f'{name}: {len(pairs)} pairs')
    return tr


def asgnet_edges(train_pairs):
    out = os.path.join(HERE, 'split', 'train', 'edges')
    os.makedirs(out, exist_ok=True)
    for _, msk in train_pairs:
        mask = cv2.imread(msk, 0)
        body = cv2.distanceTransform(mask, distanceType=cv2.DIST_L2, maskSize=5)
        body = body ** 0.5
        tmp = body[np.where(body > 0)]
        if len(tmp) != 0:
            body[np.where(body > 2)] = 255
        res = mask - body
        res = cv2.blur(res, (3, 3))
        cv2.imwrite(os.path.join(out, os.path.basename(msk)), res)
    print(f'edges: {len(os.listdir(out))} files')


def convert_mit_b3():
    sd = torch.load(os.path.join(HERE, 'pretrained_pth', 'mit_b3_hf.bin'), map_location='cpu',
                    weights_only=True)
    new = {}
    for k, v in sd.items():
        if not k.startswith('segformer.encoder.'):
            continue
        k = k[len('segformer.encoder.'):]
        p = k.split('.')
        if p[0] == 'patch_embeddings':
            i = int(p[1]) + 1
            rest = '.'.join(p[2:]).replace('layer_norm', 'norm')
            new[f'patch_embed{i}.{rest}'] = v
        elif p[0] == 'layer_norm':
            new[f'norm{int(p[1]) + 1}.{p[2]}'] = v
        elif p[0] == 'block':
            i, j, rest = int(p[1]) + 1, p[2], '.'.join(p[3:])
            rest = (rest.replace('layer_norm_1', 'norm1').replace('layer_norm_2', 'norm2')
                        .replace('attention.self.query', 'attn.q')
                        .replace('attention.self.sr', 'attn.sr')
                        .replace('attention.self.layer_norm', 'attn.norm')
                        .replace('attention.output.dense', 'attn.proj')
                        .replace('mlp.dense1', 'mlp.fc1').replace('mlp.dense2', 'mlp.fc2'))
            new[f'block{i}.{j}.{rest}'] = v
    # SegFormer stores key and value separately; MIT.py uses one fused kv layer
    for k in [k for k in new if '.attention.self.key.' in k]:
        val = k.replace('.attention.self.key.', '.attention.self.value.')
        fused = k.replace('.attention.self.key.', '.attn.kv.')
        new[fused] = torch.cat([new.pop(k), new.pop(val)], 0)
    sys.path.insert(0, os.path.join(HERE, 'CTNet'))
    from model.MIT import mit_b3
    sys.path.pop(0)
    ref = mit_b3().state_dict()
    missing = [k for k in ref if k not in new]
    extra = [k for k in new if k not in ref]
    shape = [k for k in ref if k in new and ref[k].shape != new[k].shape]
    print(f'mit_b3: {len(new)} tensors; missing {len(missing)}, unexpected {len(extra)}, '
          f'shape mismatch {len(shape)}', missing[:3], extra[:3], shape[:3])
    assert not missing and not shape, 'MiT-B3 conversion incomplete'
    torch.save({k: new[k] for k in ref}, os.path.join(HERE, 'pretrained_pth', 'mit_b3.pth'))


if __name__ == '__main__':
    tr = make_split_dirs()
    asgnet_edges(tr)
    convert_mit_b3()
