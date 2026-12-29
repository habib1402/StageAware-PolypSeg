"""
Efficiency of the final model and the retrained competitors under one pipeline: parameters, GMACs (thop), batch-1 latency, FPS, peak GPU memory at 352x352.

  model : forward pass only (input tensor already on the GPU)
  e2e   : read image from disk -> resize/normalise -> H2D -> forward -> upsample to
          native size -> sigmoid -> min-max -> D2H uint8 mask
fp32, cudnn.benchmark on, 50 warm-up + 300 timed iterations, CUDA-synchronised, median
and 95th percentile. Weights are irrelevant for timing; each model is built exactly as
trained (ours from the run's config.json, competitors from their official code).

    python3 bench_all.py --gpu 1
writes results/efficiency_all.json
"""
import argparse
import glob
import json
import os
import sys
import time

for i, a in enumerate(sys.argv):
    if a == '--gpu' and i + 1 < len(sys.argv):
        os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torchvision.transforms as T  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COMP = os.path.join(HERE, 'competitors')
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
REPO = {'polyppvt': 'Polyp-PVT', 'ctnet': 'CTNet', 'asgnet': 'ASGNet/ASGNet_26_TCSVT'}

# pretrained-weight paths hard-coded in the competitors' code -> local copies
_load = torch.load
_R = {'/pvt_v2_b3.pth': f'{COMP}/pretrained_pth/pvt_v2_b3.pth',
      'xxx/pretrained_pth/mit_b3.pth': f'{COMP}/pretrained_pth/mit_b3.pth',
      './pretrained_pth/pvt_v2_b2.pth': f'{HERE}/pretrained_pth/pvt_v2_b2.pth'}
torch.load = lambda f, *a, **k: _load(_R.get(f, f), *a, **{**k, 'weights_only': False})


def build(method):
    if method == 'ours':
        from Test import load_run
        run = sorted(glob.glob(os.path.join(HERE, 'runs', 'final_s1*')))[0]
        model, _ = load_run(run, 'best_val', 'cuda')
        return model, lambda o: o[0]
    repo = os.path.join(COMP, REPO[method])
    for m in [m for m in sys.modules if m.split('.')[0] in ('lib', 'model', 'utils')]:
        del sys.modules[m]
    saved = list(sys.path)
    # our own code also has a regular 'lib' package, which would shadow the
    # competitors' namespace packages: build them with only their repo on the path
    sys.path[:] = [repo, os.path.join(COMP, 'shims')] + [p for p in saved if os.path.realpath(p or '.') != os.path.realpath(HERE)]
    cwd = os.getcwd()
    os.chdir(repo)
    try:
        if method == 'polyppvt':
            from lib.pvt import PolypPVT
            net, head = PolypPVT(), lambda o: o[0] + o[1]           # official test: P1 + P2
        elif method == 'ctnet':
            from model.Mymodel13 import PolypModule
            net, head = PolypModule(), lambda o: o[0]
        else:
            from lib.Network_PVTV3_PS_edge_1_new import Network
            net, head = Network(channels=96), lambda o: o[4]
    finally:
        os.chdir(cwd)
        sys.path[:] = saved
    return net.cuda().eval(), head


def time_it(fn, warm=50, iters=300):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


@torch.no_grad()
def bench(method, size, files):
    model, head = build(method)
    n_par = sum(q.numel() for q in model.parameters()) / 1e6
    x = torch.randn(1, 3, size, size).cuda()
    from thop import profile
    import copy
    macs, _ = profile(copy.deepcopy(model), inputs=(x,), verbose=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ms, p95 = time_it(lambda: head(model(x)))
    peak = torch.cuda.max_memory_allocated() / 2 ** 20
    resize = T.Resize((size, size))
    st = {'i': 0}

    def e2e():
        f = files[st['i'] % len(files)]
        st['i'] += 1
        img = Image.open(f).convert('RGB')
        w, h = img.size
        t = NORM(T.functional.to_tensor(resize(img))).unsqueeze(0).cuda(non_blocking=True)
        o = torch.sigmoid(F.interpolate(head(model(t)), size=(h, w), mode='bilinear', align_corners=False))
        o = (o - o.min()) / (o.max() - o.min() + 1e-8)
        return (o * 255).byte().cpu().numpy()

    e_ms, e_p95 = time_it(e2e)
    res = {'method': method, 'params_M': round(n_par, 2), 'GMACs': round(macs / 1e9, 2),
           'model_ms': round(ms, 2), 'model_ms_p95': round(p95, 2), 'model_fps': round(1000 / ms, 1),
           'e2e_ms': round(e_ms, 2), 'e2e_ms_p95': round(e_p95, 2), 'e2e_fps': round(1000 / e_ms, 1),
           'peak_mem_MB': round(peak, 1), 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}
    del model
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu', default='1')
    p.add_argument('--size', type=int, default=352)
    p.add_argument('--methods', nargs='+', default=['ours', 'polyppvt', 'ctnet', 'asgnet'])
    p.add_argument('--images', default=os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset', 'CVC-ColonDB', 'images'))
    p.add_argument('--out', default=os.path.join(HERE, 'results', 'efficiency_all.json'))
    a = p.parse_args()
    torch.backends.cudnn.benchmark = True
    files = sorted(glob.glob(os.path.join(a.images, '*')))[:50]
    out = []
    for m in a.methods:
        r = bench(m, a.size, files)
        print(json.dumps(r), flush=True)
        out.append(r)
        json.dump(out, open(a.out, 'w'), indent=2)
    print(f'\n{"method":<10}{"Params(M)":>10}{"GMACs":>8}{"ms":>8}{"FPS":>8}{"e2e ms":>8}{"e2e FPS":>9}{"MB":>8}')
    for r in out:
        print(f"{r['method']:<10}{r['params_M']:>10}{r['GMACs']:>8}{r['model_ms']:>8}{r['model_fps']:>8}"
              f"{r['e2e_ms']:>8}{r['e2e_fps']:>9}{r['peak_mem_MB']:>8}")


if __name__ == '__main__':
    main()
