"""
Controlled re-training of competitors under the paper's protocol.

    python3 fair_train.py --method polyppvt|ctnet|asgnet --gpu 1 [--seed 1]

What is kept from each official repository (imported, not rewritten):
  architecture, loss, augmentation (their dataloader), optimiser, learning-rate
  schedule, number of epochs, multi-scale training, and the output used at test.
What follows our protocol instead:
  * training data   = our 1,305-image split (split/train), not all 1,450
  * model selection = best mean soft Dice on our 145 validation images
                      (split/val), evaluated after every epoch; the test sets are
                      never read during training (Polyp-PVT's script selected on
                      the test sets; ASGNet's on an unspecified --val_root)
  * testing         = the selected checkpoint predicts each test set once; maps
                      are scored afterwards with code/eval_maps.py
Deviations needed to run on one GPU, logged in the run folder:
  * ASGNet: batch 40 on 4 GPUs (DataParallel) -> 2 x 20 with gradient
    accumulation on one GPU (same effective batch and number of steps)
  * ASGNet / CTNet: hard-coded weight paths are redirected to pretrained_pth/
Outputs: runs/<method>_s<seed>/{log.txt, history.json, best_val.pth, final.pth}
         maps/<method>_s<seed>/<dataset>/<image>.png
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_ROOT = os.path.join(os.environ.get('POLYP_DATA', 'data'), 'TestDataset')
DATASETS = ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
REPO = {'polyppvt': 'Polyp-PVT', 'ctnet': 'CTNet', 'asgnet': 'ASGNet/ASGNet_26_TCSVT'}

p = argparse.ArgumentParser()
p.add_argument('--method', required=True, choices=list(REPO))
p.add_argument('--gpu', default='1')
p.add_argument('--seed', type=int, default=1)
p.add_argument('--accum', type=int, default=2, help='ASGNet only: batch 40 split into this many chunks (2 or 4)')
a = p.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = a.gpu

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

random.seed(a.seed)
np.random.seed(a.seed)
torch.manual_seed(a.seed)

run = f'{a.method}_s{a.seed}'
out = os.path.join(HERE, 'runs', run)
os.makedirs(out, exist_ok=True)
repo = os.path.join(HERE, REPO[a.method])
sys.path.insert(0, repo)
sys.path.append(os.path.join(HERE, "shims"))   # fvcore.nn.weight_init (imported, unused, by ASGNet)
os.chdir(out)          # relative weight paths below resolve inside the run folder
logf = open(os.path.join(out, 'log.txt'), 'a')


def log(msg):
    line = f'{time.strftime("%H:%M:%S")} {msg}'
    print(line, flush=True)
    logf.write(line + '\n')
    logf.flush()


# --- redirect hard-coded pretrained paths -------------------------------------
_load = torch.load
REDIRECT = {'/pvt_v2_b3.pth': os.path.join(HERE, 'pretrained_pth', 'pvt_v2_b3.pth'),
            'xxx/pretrained_pth/mit_b3.pth': os.path.join(HERE, 'pretrained_pth', 'mit_b3.pth'),
            './pretrained_pth/pvt_v2_b2.pth': os.path.join(HERE, '..', 'pretrained_pth',
                                                           'pvt_v2_b2.pth')}


def _redirected_load(f, *args, **kw):
    if isinstance(f, str) and f in REDIRECT:
        log(f'weights: {f} -> {REDIRECT[f]}')
        f = REDIRECT[f]
    kw.setdefault('weights_only', False)
    return _load(f, *args, **kw)


torch.load = _redirected_load

TR = os.path.join(HERE, 'split', 'train') + '/'
VA = os.path.join(HERE, 'split', 'val') + '/'


# --- method definitions (official code; see docstring) ------------------------
if a.method == 'polyppvt':
    from lib.pvt import PolypPVT
    from utils.dataloader import get_loader, test_dataset
    from utils.utils import clip_gradient, adjust_lr
    from Train import structure_loss          # official loss, verbatim

    model = PolypPVT().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=1e-4)
    loader = get_loader(TR + 'images/', TR + 'masks/', batchsize=16, trainsize=352,
                        augmentation=False)    # official default (train.sh passes nothing)
    epochs = range(1, 100)                    # official: range(1, opt.epoch), epoch=100

    def lr_step(ep):
        adjust_lr(optimizer, 1e-4, ep, 0.1, 200)

    def train_epoch(ep):
        model.train()
        for images, gts in loader:
            for rate in [0.75, 1, 1.25]:
                optimizer.zero_grad()
                images_, gts_ = images.cuda(), gts.cuda()
                ts = int(round(352 * rate / 32) * 32)
                if rate != 1:
                    images_ = F.interpolate(images_, size=(ts, ts), mode='bilinear', align_corners=True)
                    gts_ = F.interpolate(gts_, size=(ts, ts), mode='bilinear', align_corners=True)
                P1, P2 = model(images_)
                loss = structure_loss(P1, gts_) + structure_loss(P2, gts_)
                loss.backward()
                clip_gradient(optimizer, 0.5)
                optimizer.step()
        return float(loss)

    def predict(image):
        P1, P2 = model(image)
        return P1 + P2                        # official Test.py

elif a.method == 'ctnet':
    from model.Mymodel13 import PolypModule
    from utils.dataloader import get_loader, test_dataset   # Training.py's Mydataloader is absent
    from utils.utils import clip_gradient, adjust_lr
    from utils.loss import structure_loss
    from utils.pixel_contrast_cross_entropy_loss import ContrastCELoss

    model = PolypModule().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), 1e-4, weight_decay=1e-4)
    loader = get_loader(TR + 'images/', TR + 'masks/', batchsize=16, trainsize=352,
                        augmentation=False)
    epochs = range(1, 32)                     # official: range(1, opt.epoch), epoch=32
    contrast = ContrastCELoss()

    def lr_step(ep):
        adjust_lr(optimizer, 1e-4, ep, 0.1, 200)

    def train_epoch(ep):
        model.train()
        for images, gts in loader:
            for rate in [0.75, 1, 1.25]:
                optimizer.zero_grad()
                images_, gts_ = images.cuda(), gts.cuda()
                ts = int(round(352 * rate / 32) * 32)
                if rate != 1:
                    images_ = F.interpolate(images_, size=(ts, ts), mode='bilinear', align_corners=True)
                    gts_ = F.interpolate(gts_, size=(ts, ts), mode='bilinear', align_corners=True)
                P, emb = model(images_)
                loss = structure_loss(P, gts_) + 0.1 * contrast(P, emb, gts_)
                loss.backward()
                clip_gradient(optimizer, 0.5)
                optimizer.step()
        return float(loss)

    def predict(image):
        P, _ = model(image)
        return P

else:  # asgnet
    from torch import optim
    from lib.Network_PVTV3_PS_edge_1_new import Network
    from utils.data_val import get_loader, test_dataset
    from utils.utils import clip_gradient, adjust_lr, get_coef, cal_ual

    def structure_loss(pred, mask):           # verbatim from Train_PS_R_PVTV3_edge1_new1.py
        weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduce='none')
        wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
        pred = torch.sigmoid(pred)
        inter = ((pred * mask) * weit).sum(dim=(2, 3))
        union = ((pred + mask) * weit).sum(dim=(2, 3))
        wiou = 1 - (inter + 1) / (union - inter + 1)
        return (wbce + wiou).mean()

    def dice_loss(predict, target):           # verbatim
        smooth, pw = 1, 2
        valid_mask = torch.ones_like(target)
        predict = predict.contiguous().view(predict.shape[0], -1)
        target = target.contiguous().view(target.shape[0], -1)
        valid_mask = valid_mask.contiguous().view(valid_mask.shape[0], -1)
        num = torch.sum(torch.mul(predict, target) * valid_mask, dim=1) * 2 + smooth
        den = torch.sum((predict.pow(pw) + target.pow(pw)) * valid_mask, dim=1) + smooth
        return (1 - num / den).mean()

    model = Network(channels=96).cuda()
    optimizer = torch.optim.Adam(model.parameters(), 1e-4)
    cosine = optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=20, eta_min=1e-7)
    loader = get_loader(image_root=TR + 'images/', gt_root=TR + 'masks/', edge_root=TR + 'edges/',
                        batchsize=40, trainsize=352, num_workers=8)
    epochs = range(1, 80)                     # official: range(1, opt.epoch), epoch=80
    ACC = a.accum                             # 40 = ACC x (40/ACC) on one GPU

    def lr_step(ep):                          # official order: adjust_lr, then cosine.step()
        adjust_lr(optimizer, 1e-4, ep, 0.1, 80)
        cosine.step()

    def train_epoch(ep):
        model.train()
        total = len(loader)
        for i, (images, gts, edges) in enumerate(loader, start=1):
            optimizer.zero_grad()
            coef = get_coef(iter_percentage=i / total, method='cos')
            for im, gt, ed in zip(images.chunk(ACC), gts.chunk(ACC), edges.chunk(ACC)):
                im, gt, ed = im.cuda(), gt.cuda(), ed.cuda()
                preds = model(im)
                ual = cal_ual(seg_logits=preds[4], seg_gts=gt) * coef
                l_init = (structure_loss(preds[0], gt) * 0.0625 + structure_loss(preds[1], gt) * 0.125
                          + structure_loss(preds[2], gt) * 0.25 + structure_loss(preds[3], gt) * 0.5)
                l_final = structure_loss(preds[4], gt)
                l_edge = (dice_loss(preds[5], ed) * 0.0625 + dice_loss(preds[6], ed) * 0.125
                          + dice_loss(preds[7], ed) * 0.25 + dice_loss(preds[8], ed) * 0.5)
                loss = (l_init + l_final + l_edge + 2 * ual) * im.shape[0] / images.shape[0]
                loss.backward()
            clip_gradient(optimizer, 0.5)
            optimizer.step()
        return float(loss) * ACC

    def predict(image):
        return model(image)[4]                # official Test.py / val()


# --- validation on our split, and test-map export ------------------------------
def soft_dice_folder(image_root, gt_root, save_dir=None):
    model.eval()
    tl = test_dataset(image_root, gt_root, 352)
    dices = []
    with torch.no_grad():
        for _ in range(tl.size):
            item = tl.load_data()
            image, gt, name = item[0], item[1], item[2]
            gt = np.asarray(gt, np.float32)
            gt /= (gt.max() + 1e-8)
            res = F.interpolate(predict(image.cuda()), size=gt.shape, mode='bilinear',
                                align_corners=False)
            res = res.sigmoid().cpu().numpy().squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            dices.append((2 * (res * gt).sum() + 1) / (res.sum() + gt.sum() + 1))
            if save_dir:
                import cv2
                os.makedirs(save_dir, exist_ok=True)
                cv2.imwrite(os.path.join(save_dir, os.path.splitext(name)[0] + '.png'),
                            (res * 255).astype(np.uint8))
    return float(np.mean(dices))


log(f'{a.method} seed {a.seed} gpu {a.gpu}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M '
    f'params, {len(loader.dataset)} train images, {len(list(epochs))} epochs')
hist, best, t0 = [], -1.0, time.time()
for ep in epochs:
    lr_step(ep)
    loss = train_epoch(ep)
    vd = soft_dice_folder(VA + 'images/', VA + 'masks/')
    hist.append({'epoch': ep, 'loss': loss, 'val_dice': vd, 'minutes': (time.time() - t0) / 60})
    json.dump(hist, open(os.path.join(out, 'history.json'), 'w'), indent=1)
    if vd > best:
        best = vd
        torch.save(model.state_dict(), os.path.join(out, 'best_val.pth'))
    log(f'ep {ep:03d} loss {loss:.4f} val_dice {vd:.4f} best {best:.4f} '
        f'lr {optimizer.param_groups[0]["lr"]:.2e} {(time.time() - t0) / 60:.1f} min')
torch.save(model.state_dict(), os.path.join(out, 'final.pth'))

model.load_state_dict(_load(os.path.join(out, 'best_val.pth'), map_location='cuda'))
best_ep = max(hist, key=lambda h: h['val_dice'])['epoch']
log(f'selected epoch {best_ep} (val dice {best:.4f}); predicting test sets once')
for ds in DATASETS:
    d = soft_dice_folder(f'{TEST_ROOT}/{ds}/images/', f'{TEST_ROOT}/{ds}/masks/',
                         save_dir=os.path.join(HERE, 'maps', run, ds))
    log(f'test {ds}: soft dice {d:.4f}')
log(f'done; score with: cd ../code && python3 eval_maps.py --maps {HERE}/maps/{run} --name {run}_fair')
