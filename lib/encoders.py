"""
Encoders. Each returns the four pyramid features (strides 4, 8, 16, 32) in NCHW
plus their channel widths; the segmentation network keeps the last three.

PVTv2 variants use the original PVTv2 code path (lib/pvtv2.py) with the official
ImageNet-1k checkpoints in ./pretrained_pth. Other backbones come from timm and
are only used for the encoder comparison.
"""

import logging
import os

import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_PRETRAINED = os.path.join(_HERE, '..', 'pretrained_pth')


def _pvt(variant):
    from lib import pvtv2
    backbone = getattr(pvtv2, variant)()
    path = os.path.join(_PRETRAINED, f'{variant}.pth')
    if os.path.exists(path):
        sd = torch.load(path, map_location='cpu')
        own = backbone.state_dict()
        hit = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        own.update(hit)
        backbone.load_state_dict(own)
        logging.info(f'{variant}: loaded {len(hit)}/{len(own)} pretrained tensors from {path}')
    else:
        # Training from scratch would silently invalidate every number, so refuse.
        raise FileNotFoundError(f'{variant}: pretrained weights not found at {path}')
    ch = [backbone.patch_embed1.proj.out_channels, backbone.patch_embed2.proj.out_channels,
          backbone.patch_embed3.proj.out_channels, backbone.patch_embed4.proj.out_channels]
    return backbone, ch


class TimmEncoder(nn.Module):
    def __init__(self, name, out_indices=(0, 1, 2, 3), nhwc=False, hf_weights=None, **kw):
        super().__init__()
        import timm
        kwargs = dict(features_only=True, out_indices=out_indices, **kw)
        if hf_weights is not None:
            from huggingface_hub import hf_hub_download
            f = hf_hub_download(hf_weights, 'model.safetensors')
            self.model = timm.create_model(name, pretrained=True,
                                           pretrained_cfg_overlay=dict(file=f), **kwargs)
        else:
            self.model = timm.create_model(name, pretrained=True, **kwargs)
        self.nhwc = nhwc
        self.channels = list(self.model.feature_info.channels())
        logging.info(f'{name}: timm pretrained, channels={self.channels}')

    def forward(self, x):
        feats = self.model(x)
        if self.nhwc:
            feats = [f.permute(0, 3, 1, 2).contiguous() for f in feats]
        return feats


ENCODERS = {
    'pvt_v2_b2': lambda: _pvt('pvt_v2_b2'),
    'pvt_v2_b5': lambda: _pvt('pvt_v2_b5'),
    'convnext_base_dinov3': lambda: TimmEncoder(
        'convnext_base', hf_weights='timm/convnext_base.dinov3_lvd1689m'),
    'convnext_small_dinov3': lambda: TimmEncoder(
        'convnext_small', hf_weights='timm/convnext_small.dinov3_lvd1689m'),
    'convnext_tiny_dinov3': lambda: TimmEncoder(
        'convnext_tiny', hf_weights='timm/convnext_tiny.dinov3_lvd1689m'),
}


def build_encoder(name):
    if name not in ENCODERS:
        raise ValueError(f'unknown encoder {name!r}; choices {sorted(ENCODERS)}')
    out = ENCODERS[name]()
    if isinstance(out, tuple):
        return out
    return out, out.channels
