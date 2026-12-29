"""
StageSeg: stage-aware refinement with frozen Sobel boundary priors for polyp
segmentation.

Some docstrings below note details the paper does not spell out (padding,
normalisation, kernel layout).

Tensor shapes for a 352 x 352 input, PVTv2-B2, width C (default 64):

    X1:  64 x 88 x 88   (stride 4)   -> edge branch
    X2: 128 x 44 x 44   (stride 8)   -> stream S1 (shallow)
    X3: 320 x 22 x 22   (stride 16)  -> stream S2 (intermediate)
    X4: 512 x 11 x 11   (stride 32)  -> stream S3 (deep)

    Proj_s : C_s x h x w -> C x h x w  1x1 conv + BN + ReLU (prfe='none', default)
    S1     : PF1( OSA(F1), F1 )          C x 44 x 44
    S2     : BFE( GFR(F2) )              C x 22 x 22
    S3     : PF2( SCA(GFR(F3)), F3 )     C x 11 x 11
    Align  : 1x1 conv per stream, width only (no resampling)
    CGD    : D3 at 11, D2 at 22, D1 at 44
    Edge   : X1 -> 1x1 -> BFE -> edge head (88 x 88), fused with Up2(D1) -> P = Up4(head)

forward() returns logits (P, aux_S1, aux_S3[, edge]) at input resolution.
Only P is used at inference. With ls=True every refinement module except OSA
is wrapped in a LayerScale residual (gamma initialised to 1e-3).
PRFE is an older multi-scale block, kept only for the ablation; it is off by default.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from lib.encoders import build_encoder


def conv_bn_act(cin, cout, k=1, d=1, groups=1, act=nn.ReLU):
    pad = d * (k - 1) // 2
    layers = [nn.Conv2d(cin, cout, k, padding=pad, dilation=d, groups=groups, bias=False),
              nn.BatchNorm2d(cout)]
    if act is not None:
        layers.append(act(inplace=True) if act is nn.ReLU else act())
    return nn.Sequential(*layers)


def up(x, size):
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class LayerScale(nn.Module):
    """Per-channel residual scale, initialised near zero, so a refinement
    module starts as the identity on the pretrained features and only departs
    from it as far as training finds useful. Disabled -> multiply by 1."""

    def __init__(self, c, enabled=False, init=1e-3):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.gamma = nn.Parameter(torch.full((1, c, 1, 1), init))

    def forward(self, x):
        return x * self.gamma if self.enabled else x


_SOBEL = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])


def sobel_mag(p):
    """Frozen Sobel gradient magnitude of a 1-channel map in [0,1], scaled to
    [0,1] (the largest possible response of a step edge is 4)."""
    k = torch.stack([_SOBEL, _SOBEL.t()]).unsqueeze(1).to(p)
    g = F.conv2d(F.pad(p, (1, 1, 1, 1), mode='replicate'), k)
    return (g.pow(2).sum(1, keepdim=True) + 1e-6).sqrt().div(4).clamp(max=1)


# --------------------------------------------------------------------------- #
# PRFE  (older multi-scale block, ablation only)
# --------------------------------------------------------------------------- #
class DSConv(nn.Module):
    """Depthwise 3x3 (dilation r, zero padding r, so size is kept) -> BN -> ReLU
    -> pointwise 1x1 -> BN -> ReLU."""

    def __init__(self, c, r):
        super().__init__()
        self.dw = conv_bn_act(c, c, 3, d=r, groups=c)
        self.pw = conv_bn_act(c, c, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class StdConv(nn.Module):
    """Standard dilated 3x3 (ablation: 'standard convolutions')."""

    def __init__(self, c, r):
        super().__init__()
        self.conv = conv_bn_act(c, c, 3, d=r)

    def forward(self, x):
        return self.conv(x)


class PRFE(nn.Module):
    """
    mode='cascade'  : branch k receives F_hat + F^(k-1)  (original variant)
    mode='parallel' : every branch receives F_hat         (ASPP-style ablation)
    mode='none'     : projection only (w/o PRFE)
    The outer residual is taken on the projected feature F_hat,
    because F_s (C_s channels) and the fused output (C channels) differ in width.
    """

    def __init__(self, cin, c, rates=(1, 3, 5), mode='cascade', conv='ds', residual=True,
                 gc=False, ls=False):
        super().__init__()
        self.mode, self.residual, self.gc, self.v2 = mode, residual, gc, ls
        self.proj = conv_bn_act(cin, c, 1)
        if mode == 'none':
            return
        block = DSConv if conv == 'ds' else StdConv
        self.branches = nn.ModuleList([block(c, r) for r in rates])
        if gc:  # image-level context, which dilated 3x3 branches cannot see
            self.gpool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1, bias=False),
                                       nn.ReLU(inplace=True))
        n = len(rates) + int(gc)
        self.fuse = nn.Sequential(nn.Conv2d(c * n, c, 1, bias=False), nn.BatchNorm2d(c))
        self.act = nn.GELU()
        self.scale = LayerScale(c, ls)

    def forward(self, x):
        f = self.proj(x)
        if self.mode == 'none':
            return f
        outs, prev = [], None
        for br in self.branches:
            inp = f if (self.mode == 'parallel' or prev is None) else f + prev
            prev = br(inp)
            outs.append(prev)
        if self.gc:
            outs.append(self.gpool(f).expand_as(f))
        y = self.fuse(torch.cat(outs, 1))
        if self.v2:  # identity at init; no activation on the skip path
            return f + self.scale(self.act(y))
        return self.act(y + f) if self.residual else self.act(y)


# --------------------------------------------------------------------------- #
# OSA  (Sec. 3.3)
# --------------------------------------------------------------------------- #
class OSA(nn.Module):
    """Spatial attention from four channel statistics: mean, max, median, variance.
    Phi_2D is a 7x7 conv (4 -> 1, padding 3) followed by BN."""

    def __init__(self, c, k=7, v2=False, ls=False):
        super().__init__()
        self.v2 = v2
        self.conv = nn.Sequential(nn.Conv2d(4, 1, k, padding=k // 2, bias=False), nn.BatchNorm2d(1))
        if v2:
            # variant: the same four order statistics taken over space give a channel
            # descriptor; a 1-D conv across channels (ECA-style) turns it into a
            # channel gate. The output is residual, so OSA can emphasise but no
            # longer only suppress (v1 shrank its input to ~60 % of its norm).
            self.cconv = nn.Conv1d(4, 1, 5, padding=2, bias=False)
            self.scale = LayerScale(c, ls)

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        mx = x.amax(1, keepdim=True)
        md = x.median(1, keepdim=True).values
        var = x.var(1, keepdim=True, unbiased=False)
        m = torch.sigmoid(self.conv(torch.cat([mu, mx, md, var], 1)))
        if not self.v2:
            return x * m
        z = x.flatten(2)
        cs = torch.stack([z.mean(-1), z.amax(-1), z.median(-1).values, z.var(-1, unbiased=False)], 1)
        mc = torch.sigmoid(self.cconv(cs)).unsqueeze(-1)          # B x 1 x C x 1
        mc = mc.transpose(1, 2)                                     # B x C x 1 x 1
        return x + self.scale(x * (m * mc))


# --------------------------------------------------------------------------- #
# GFR  (Sec. 3.4)
# --------------------------------------------------------------------------- #
class GFR(nn.Module):
    def __init__(self, c, ls=False):
        super().__init__()
        self.scale = LayerScale(c, ls)
        self.expand = nn.Conv2d(c, 2 * c, 1, bias=False)
        self.dw1 = nn.Conv2d(c, c, 3, padding=1, dilation=1, groups=c, bias=False)
        self.dw2 = nn.Conv2d(c, c, 3, padding=2, dilation=2, groups=c, bias=False)
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        u1, u2 = self.expand(x).chunk(2, 1)
        return x + self.scale(self.proj(self.dw1(u1) * self.dw2(u2)))


# --------------------------------------------------------------------------- #
# BFE  (Sec. 3.5)
# --------------------------------------------------------------------------- #
_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
_LAPLACE = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


class BFE(nn.Module):
    """
    kernel:
      'sobel'        frozen Sobel pair, per channel (depthwise)       [proposed]
      'sobel_learn'  Sobel-initialised depthwise kernels, trainable
      'learn'        randomly-initialised depthwise 3x3 pair, trainable
      'laplace'      frozen Laplacian, per channel                    [MEGANet-style]
    desc: 'full' [Gx;Gy;E] | 'mag' [E] | 'dir' [Gx;Gy]
    gate: 'mul' F + F*B | 'add' F + B

    Kernels are applied independently to every channel (groups=C).
    Feature maps are replicate-padded by 1 pixel before the gradient, so the
    image border does not create an artificial edge. eps = 1e-6 inside the
    square root only keeps the derivative of sqrt finite at zero.
    The gradient is computed in fp32 even under mixed precision.
    """

    def __init__(self, c, kernel='sobel', desc='full', gate='mul', eps=1e-6, ls=False):
        super().__init__()
        self.scale = LayerScale(c, ls)
        self.c, self.kernel, self.desc, self.gate, self.eps = c, kernel, desc, gate, eps
        if kernel == 'laplace':
            w = _LAPLACE.expand(c, 1, 3, 3).clone()
            self.register_buffer('wl', w)
            n_in = c
        else:
            wx = _SOBEL_X.expand(c, 1, 3, 3).clone()
            wy = _SOBEL_X.t().expand(c, 1, 3, 3).clone()
            if kernel == 'sobel':
                self.register_buffer('wx', wx)
                self.register_buffer('wy', wy)
            elif kernel == 'sobel_learn':
                self.wx, self.wy = nn.Parameter(wx), nn.Parameter(wy)
            elif kernel == 'learn':
                self.wx = nn.Parameter(torch.randn_like(wx) * (2.0 / 9) ** 0.5)
                self.wy = nn.Parameter(torch.randn_like(wy) * (2.0 / 9) ** 0.5)
            else:
                raise ValueError(kernel)
            n_in = {'full': 3 * c, 'mag': c, 'dir': 2 * c}[desc]
        self.fuse = nn.Sequential(nn.Conv2d(n_in, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def descriptor(self, x):
        xp = F.pad(x.float(), (1, 1, 1, 1), mode='replicate')
        if self.kernel == 'laplace':
            return F.conv2d(xp, self.wl.float(), groups=self.c)
        gx = F.conv2d(xp, self.wx.float(), groups=self.c)
        gy = F.conv2d(xp, self.wy.float(), groups=self.c)
        e = torch.sqrt(gx * gx + gy * gy + self.eps)
        return {'full': torch.cat([gx, gy, e], 1), 'mag': e, 'dir': torch.cat([gx, gy], 1)}[self.desc]

    def forward(self, x):
        with torch.autocast(device_type='cuda', enabled=False):
            d = self.descriptor(x)
        b = self.fuse(d.to(x.dtype))
        if self.gate == 'add':
            return x + self.scale(b)
        return x + self.scale(x * torch.sigmoid(b))


# --------------------------------------------------------------------------- #
# SCA  (Sec. 3.6)
# --------------------------------------------------------------------------- #
class SCA(nn.Module):
    """
    strip: strip length L (1xL and Lx1); 0 disables the strips (square only).
    identity: keep the identity path in the concatenation.
    """

    def __init__(self, c, strip=7, square=True, identity=True, ls=False):
        super().__init__()
        self.scale = LayerScale(c, ls)
        self.identity = identity
        br = []
        if strip > 0:
            br.append(nn.Sequential(nn.Conv2d(c, c, (1, strip), padding=(0, strip // 2), bias=False),
                                    nn.BatchNorm2d(c)))
            br.append(nn.Sequential(nn.Conv2d(c, c, (strip, 1), padding=(strip // 2, 0), bias=False),
                                    nn.BatchNorm2d(c)))
        if square:
            br.append(nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)))
        self.branches = nn.ModuleList(br)
        n = len(br) + int(identity)
        self.fuse = nn.Sequential(nn.Conv2d(n * c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        feats = [b(x) for b in self.branches] + ([x] if self.identity else [])
        return x + self.scale(x * torch.sigmoid(self.fuse(torch.cat(feats, 1))))


# --------------------------------------------------------------------------- #
# PF  (Sec. 3.7)
# --------------------------------------------------------------------------- #
class PF(nn.Module):
    """
    mode: 'gate' convex spatial-channel gate (proposed) | 'add' A+B |
          'cat' 1x1 over [A;B] | 'scalar' one learned weight
    shortcut: the additive "+ A" term
    """

    def __init__(self, c, mode='gate', shortcut=True, ls=False):
        super().__init__()
        self.scale = LayerScale(c, ls)
        self.mode, self.shortcut = mode, shortcut
        if mode == 'gate':
            self.gate = nn.Conv2d(2 * c, c, 3, padding=1)
        elif mode == 'cat':
            self.cat = nn.Conv2d(2 * c, c, 1, bias=False)
        elif mode == 'scalar':
            self.w = nn.Parameter(torch.zeros(1))
        self.out = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, a, b):
        if self.mode == 'gate':
            g = torch.sigmoid(self.gate(torch.cat([a, b], 1)))
            m = g * a + (1 - g) * b
        elif self.mode == 'add':
            m = a + b
        elif self.mode == 'cat':
            m = self.cat(torch.cat([a, b], 1))
        else:
            g = torch.sigmoid(self.w)
            m = g * a + (1 - g) * b
        y = self.out(m)
        return self.scale(y) + a if self.shortcut else y


# --------------------------------------------------------------------------- #
# CGD  (Sec. 3.8)
# --------------------------------------------------------------------------- #
class ResUnit(nn.Module):
    """Residual unit R_s of the decoder."""

    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(conv_bn_act(c, c, 3), nn.Conv2d(c, c, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(c))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(x + self.body(x))


class CGD(nn.Module):
    """
    D_s = R_s( W_r * ( [F~_s ; U] * (1 + sigmoid(W_c * U)) ) ),
    U = up2(D_{s+1}); W_c: C -> 2C (per-channel, per-position context gate);
    W_r: 2C -> C (1x1) restores the width before the residual unit.
    mode='cgd' | 'nogate' (w/o context gate) | 'plain' (top-down add, no gate)
    """

    def __init__(self, c, mode='cgd', bgd=False, ls=False):
        super().__init__()
        self.mode, self.bgd = mode, bgd
        self.r3 = ResUnit(c)
        self.r2, self.r1 = ResUnit(c), ResUnit(c)
        if bgd:
            # v2 boundary-guided decoding: each level gets a coarse prediction
            # from the level below. Its frozen-Sobel magnitude marks where the
            # polyp contour currently is, and 1 - p (reverse attention) marks
            # what is not yet segmented; both re-weight the skip feature.
            self.h3, self.h2 = nn.Conv2d(c, 1, 1), nn.Conv2d(c, 1, 1)
            self.b2 = conv_bn_act(2 * c, c, 3)
            self.b1 = conv_bn_act(2 * c, c, 3)
            self.s2, self.s1 = LayerScale(c, ls), LayerScale(c, ls)
        if mode == 'plain':
            return
        self.g2 = nn.Conv2d(c, 2 * c, 1)
        self.g1 = nn.Conv2d(c, 2 * c, 1)
        self.w2 = conv_bn_act(2 * c, c, 1)
        self.w1 = conv_bn_act(2 * c, c, 1)

    def _level(self, f, d, gate, w, r):
        u = up(d, f.shape[-2:])
        if self.mode == 'plain':
            return r(f + u)
        x = torch.cat([f, u], 1)
        if self.mode == 'cgd':
            x = x * (1 + torch.sigmoid(gate(u)))
        return r(w(x))

    @staticmethod
    def _guide(f, coarse, conv, scale):
        with torch.autocast(device_type='cuda', enabled=False):   # fp32: sqrt near 0
            p = torch.sigmoid(up(coarse.float(), f.shape[-2:]))
            b = sobel_mag(p).to(f.dtype)
        return f + scale(conv(torch.cat([f * b, f * (1 - p.to(f.dtype))], 1)))

    def forward(self, f1, f2, f3):
        d3 = self.r3(f3)
        coarse = []
        if self.bgd:
            p3 = self.h3(d3)
            f2 = self._guide(f2, p3, self.b2, self.s2)
            coarse.append(p3)
        d2 = self._level(f2, d3, getattr(self, 'g2', None), getattr(self, 'w2', None), self.r2)
        if self.bgd:
            p2 = self.h2(d2)
            f1 = self._guide(f1, p2, self.b1, self.s1)
            coarse.append(p2)
        d1 = self._level(f1, d2, getattr(self, 'g1', None), getattr(self, 'w1', None), self.r1)
        return (d1, coarse) if self.bgd else d1


# --------------------------------------------------------------------------- #
# Full network
# --------------------------------------------------------------------------- #
class StageAwareNet(nn.Module):
    """
    assign: which refinement each stream gets.
      'ours'        OSA(S1); GFR+BFE(S2); GFR+SCA(S3)
      'osa_all'     OSA on S1,S2,S3, BFE(S2), SCA(S3)
      'gfr_all'     GFR on S1,S2,S3, BFE(S2), SCA(S3)
      'swap'        GFR(S1); OSA+BFE(S2); OSA+SCA(S3)        (keeps BFE and SCA)
      'priors_swap' OSA(S1); GFR+SCA(S2); GFR+BFE(S3)
      'none'        no scale-specific attention, priors kept
      'shared_gfr'  as 'ours' but one GFR shared by S2 and S3
    use_bfe / use_sca / use_pf1 / use_pf2 switch the modules off for the
    cumulative ablation; 'baseline' = PVT + plain decoder (no PRFE/attention/PF).
    """

    def __init__(self, encoder='pvt_v2_b2', channel=64, prfe='cascade', rates=(1, 3, 5),
                 prfe_conv='ds', prfe_residual=True, assign='ours',
                 use_bfe=True, bfe_kernel='sobel', bfe_desc='full', bfe_gate='mul',
                 use_sca=True, sca_strip=7, sca_identity=True,
                 use_pf1=True, use_pf2=True, pf_mode='gate', pf_shortcut=True,
                 decoder='cgd', deep_sup=True, edge_branch=False, edge_bfe=True,
                 ls=False, prfe_gc=False, osa_v2=False, bgd=False):
        super().__init__()
        c = channel
        self.backbone, ch = build_encoder(encoder)
        self.enc_channels = ch
        cs = ch[1:]
        self.assign, self.deep_sup = assign, deep_sup

        self.prfe = nn.ModuleList([PRFE(cs[i], c, rates, prfe, prfe_conv, prfe_residual,
                                        gc=prfe_gc, ls=ls) for i in range(3)])

        def att(kind):
            return {'osa': lambda: OSA(c, v2=osa_v2, ls=ls), 'gfr': lambda: GFR(c, ls=ls),
                    'id': nn.Identity}[kind]()

        plan = {
            'ours': ('osa', 'gfr', 'gfr'), 'osa_all': ('osa', 'osa', 'osa'),
            'gfr_all': ('gfr', 'gfr', 'gfr'), 'swap': ('gfr', 'osa', 'osa'),
            'priors_swap': ('osa', 'gfr', 'gfr'), 'none': ('id', 'id', 'id'),
            'shared_gfr': ('osa', 'gfr', 'gfr'),
        }[assign]
        self.att = nn.ModuleList([att(k) for k in plan])
        if assign == 'shared_gfr':
            self.att[2] = self.att[1]

        bfe = BFE(c, bfe_kernel, bfe_desc, bfe_gate, ls=ls) if use_bfe else nn.Identity()
        sca = SCA(c, sca_strip, True, sca_identity, ls=ls) if use_sca else nn.Identity()
        # priors_swap moves the boundary prior to S3 and the shape prior to S2
        self.prior2, self.prior3 = (sca, bfe) if assign == 'priors_swap' else (bfe, sca)

        self.pf1 = PF(c, pf_mode, pf_shortcut, ls=ls) if use_pf1 else None
        self.pf2 = PF(c, pf_mode, pf_shortcut, ls=ls) if use_pf2 else None

        self.align = nn.ModuleList([conv_bn_act(c, c, 1) for _ in range(3)])
        self.decoder = CGD(c, decoder, bgd=bgd, ls=ls)
        self.head = nn.Conv2d(c, 1, 1)
        if deep_sup:
            self.aux1 = nn.Conv2d(c, 1, 1)
            self.aux2 = nn.Conv2d(c, 1, 1)

        # Round 4: stride-4 boundary branch (X1). The frozen-Sobel prior runs where
        # polyp edges are still sharp; an edge head is supervised with the mask
        # contour, and the edge feature refines the decoder output at stride 4.
        self.edge_branch = edge_branch
        if edge_branch:
            self.e_proj = conv_bn_act(ch[0], c, 1)
            self.e_bfe = BFE(c, bfe_kernel, bfe_desc, bfe_gate, ls=ls) if edge_bfe else nn.Identity()
            self.e_head = nn.Conv2d(c, 1, 1)
            self.e_fuse = nn.Sequential(conv_bn_act(2 * c, c, 1), ResUnit(c))

    def forward(self, x, return_features=False):
        size = x.shape[-2:]
        feats = self.backbone(x)
        x2, x3, x4 = feats[1], feats[2], feats[3]

        f1, f2, f3 = self.prfe[0](x2), self.prfe[1](x3), self.prfe[2](x4)

        a1 = self.att[0](f1)
        s1 = self.pf1(a1, f1) if self.pf1 is not None else a1

        s2 = self.prior2(self.att[1](f2))

        a3 = self.prior3(self.att[2](f3))
        s3 = self.pf2(a3, f3) if self.pf2 is not None else a3

        t1, t2, t3 = self.align[0](s1), self.align[1](s2), self.align[2](s3)
        d1 = self.decoder(t1, t2, t3)
        coarse = []
        if isinstance(d1, tuple):
            d1, coarse = d1
        e0 = None
        if self.edge_branch:
            e0 = self.e_bfe(self.e_proj(feats[0]))
            d1 = self.e_fuse(torch.cat([e0, up(d1, e0.shape[-2:])], 1))
        p = up(self.head(d1), size)

        if self.deep_sup:
            o = (p, up(self.aux1(s1), size), up(self.aux2(s3), size))
        else:
            o = (p,)
        o = o + tuple(up(c_, size) for c_ in coarse)   # coarse decoder outputs (bgd variant only)
        if e0 is not None:
            o = o + (up(self.e_head(e0), size),)   # last output = edge logit
        if return_features:
            return o, {'f1': f1, 'f2': f2, 'f3': f3, 's1': s1, 's2': s2, 's3': s3, 'd1': d1}
        return o
