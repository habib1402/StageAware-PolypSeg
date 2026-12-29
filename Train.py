"""
Training for the stage-aware refinement network .

Protocol:
  * 1,450 PraNet training images (900 Kvasir-SEG + 550 CVC-ClinicDB). A fixed,
    source-stratified 10 % validation split is carved from these images only
    (split_seed=42, identical for every seed and every variant). The split
    manifest is written to each run folder.
  * The checkpoint is selected on validation Dice only. The five test sets are
    evaluated once per criterion after training; no test image influences
    selection. Both 'best_val' and 'final_epoch' (no selection) are logged.
  * Per-epoch training loss and validation Dice/IoU are saved in history.json
    (validation curves requested by the editor).
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid


def _early_gpu_select():
    for i, a in enumerate(sys.argv):
        if a == '--gpu' and i + 1 < len(sys.argv):
            os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[i + 1]
        elif a.startswith('--gpu='):
            os.environ['CUDA_VISIBLE_DEVICES'] = a.split('=', 1)[1]


_early_gpu_select()

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from lib.model import StageAwareNet  # noqa: E402
from utils.ablation_log import DATASETS, append_row  # noqa: E402
from utils.dataloader import get_loader  # noqa: E402
from utils.evaluate import evaluate_all, evaluate_pairs  # noqa: E402
from utils.losses import edge_loss, get_loss  # noqa: E402
from utils.reproducibility import make_generator, seed_everything, worker_init_fn  # noqa: E402
from utils.split import make_split  # noqa: E402
from utils.utils import AvgMeter, CosineWarmupScheduler, clip_gradient  # noqa: E402

DEFAULT_ROOT = os.environ.get('POLYP_DATA', 'data')

MODEL_KEYS = ['encoder', 'channel', 'prfe', 'rates', 'prfe_conv', 'prfe_residual', 'assign',
              'use_bfe', 'bfe_kernel', 'bfe_desc', 'bfe_gate', 'use_sca', 'sca_strip',
              'sca_identity', 'use_pf1', 'use_pf2', 'pf_mode', 'pf_shortcut', 'decoder',
              'deep_sup', 'edge_branch', 'edge_bfe', 'ls', 'prfe_gc', 'osa_v2', 'bgd']


def model_kwargs(cfg):
    # getattr default keeps configs written without edge keys loadable (no edge keys)
    kw = {k: getattr(cfg, k) for k in MODEL_KEYS if hasattr(cfg, k)}
    kw['rates'] = tuple(int(r) for r in cfg.rates.split(','))
    return kw


def build_model(cfg):
    return StageAwareNet(**model_kwargs(cfg))


class Trainer:

    def __init__(self, cfg):
        self.cfg = cfg
        self.run_id = f'{cfg.tag}_s{cfg.seed}_{uuid.uuid4().hex[:6]}'
        self.out_dir = os.path.join(cfg.out_root, self.run_id)
        os.makedirs(self.out_dir, exist_ok=True)
        logging.basicConfig(filename=os.path.join(self.out_dir, 'train.log'),
                            format='[%(asctime)s] %(message)s', level=logging.INFO,
                            filemode='w', datefmt='%Y-%m-%d %H:%M:%S')
        logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
        seed_everything(cfg.seed, deterministic=cfg.deterministic)
        logging.info(f'run_id={self.run_id} config={vars(cfg)}')
        with open(os.path.join(self.out_dir, 'config.json'), 'w') as f:
            json.dump(vars(cfg), f, indent=2)

        self._setup_data()
        self._setup_model()
        self.best_val, self.best_epoch, self.history = -1.0, -1, []

    def _setup_data(self):
        cfg = self.cfg
        img, msk = os.path.join(cfg.train_path, 'images'), os.path.join(cfg.train_path, 'masks')
        train_pairs, self.val_pairs = make_split(
            img, msk, val_frac=cfg.val_frac, split_seed=cfg.split_seed,
            manifest_path=os.path.join(self.out_dir, 'split_manifest.json'))
        self.train_loader = get_loader(
            img, msk, batchsize=cfg.batchsize, trainsize=cfg.trainsize,
            augmentation=cfg.augmentation, pairs=train_pairs, aug_mode=cfg.aug,
            small_oversample=getattr(cfg, 'small_oversample', 0.0),
            num_workers=cfg.num_workers, generator=make_generator(cfg.seed),
            worker_init_fn=worker_init_fn)
        self.total_step = len(self.train_loader)
        self.size_rates = [0.75, 1.0, 1.25] if cfg.multiscale else [1.0]
        logging.info(f'{len(train_pairs)} train / {len(self.val_pairs)} val, '
                     f'{self.total_step} batches/epoch, scales={self.size_rates}')

    def _setup_model(self):
        cfg = self.cfg
        self.model = build_model(cfg).cuda()
        self.loss_fn = get_loss(cfg.loss)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        logging.info(f'params {self.n_params:,} (encoder {cfg.encoder}, ch {self.model.enc_channels})')

        backbone, rest = [], []
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                (backbone if n.startswith('backbone.') else rest).append(p)
        groups = [{'params': backbone, 'lr': cfg.lr * cfg.backbone_lr_mult},
                  {'params': rest, 'lr': cfg.lr}]
        self.optimizer = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
        steps = self.total_step * len(self.size_rates)
        self.scheduler = CosineWarmupScheduler(self.optimizer, total_steps=cfg.epoch * steps,
                                               warmup_steps=cfg.warmup_epochs * steps,
                                               min_lr=cfg.min_lr)
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

        # Exponential moving average of the weights (BN buffers included). When
        # enabled, validation, checkpoint selection and testing all use the EMA
        # weights; the saved .pth files hold the averaged weights, so Test.py
        # loads them unchanged.
        self.ema = None
        if cfg.ema > 0:
            from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
            self.ema = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema),
                                     use_buffers=True)
            logging.info(f'EMA enabled, decay {cfg.ema}')

    def eval_model(self):
        return self.ema.module if self.ema is not None else self.model

    def train_epoch(self, epoch):
        self.model.train()
        meter = AvgMeter()
        for i, (images, gts) in enumerate(self.train_loader, start=1):
            for rate in self.size_rates:
                self.optimizer.zero_grad(set_to_none=True)
                img, gt = images.cuda(non_blocking=True), gts.cuda(non_blocking=True)
                if rate != 1.0:
                    sz = int(round(self.cfg.trainsize * rate / 32) * 32)
                    img = F.interpolate(img, size=(sz, sz), mode='bilinear', align_corners=True)
                    gt = F.interpolate(gt, size=(sz, sz), mode='bilinear', align_corners=True)
                with torch.cuda.amp.autocast(enabled=self.cfg.amp):
                    outs = self.model(img)
                    seg = outs[:-1] if self.cfg.edge_branch else outs
                    loss = self.loss_fn(seg[0], gt)
                    for o in seg[1:]:
                        loss = loss + self.cfg.aux_weight * self.loss_fn(o, gt)
                    if self.cfg.edge_branch and self.cfg.edge_weight > 0:
                        loss = loss + self.cfg.edge_weight * edge_loss(outs[-1], gt)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                clip_gradient(self.optimizer, self.cfg.clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                if self.ema is not None:
                    self.ema.update_parameters(self.model)
                if rate == 1.0:
                    meter.update(loss.data, self.cfg.batchsize)
            if i % 40 == 0 or i == self.total_step:
                logging.info(f'ep {epoch:03d}/{self.cfg.epoch:03d} step {i:04d}/{self.total_step:04d} '
                             f'loss {meter.show():.4f} lr {self.scheduler.get_last_lr()[-1]:.2e}')
        return float(meter.show())

    def run(self):
        cfg, t0 = self.cfg, time.time()
        for epoch in range(1, cfg.epoch + 1):
            tl = self.train_epoch(epoch)
            val = evaluate_pairs(self.eval_model(), self.val_pairs, cfg.trainsize)
            self.history.append({'epoch': epoch, 'train_loss': tl,
                                 'val_dice': val['dice'], 'val_iou': val['iou'],
                                 'minutes': round((time.time() - t0) / 60, 2)})
            logging.info(f'ep {epoch:03d} VAL dice={val["dice"]:.4f} iou={val["iou"]:.4f}')
            if val['dice'] > self.best_val:
                self.best_val, self.best_epoch = val['dice'], epoch
                torch.save(self.eval_model().state_dict(), os.path.join(self.out_dir, 'best_val.pth'))
                logging.info(f'  new best val dice {self.best_val:.4f} @ epoch {epoch}')
            with open(os.path.join(self.out_dir, 'history.json'), 'w') as f:
                json.dump(self.history, f, indent=2)
        torch.save(self.eval_model().state_dict(), os.path.join(self.out_dir, 'final.pth'))
        minutes = (time.time() - t0) / 60
        logging.info(f'training done in {minutes:.1f} min')
        return self.report(minutes)

    def report(self, minutes):
        cfg = self.cfg
        config = dict(vars(cfg), n_params=self.n_params, train_minutes=round(minutes, 1))
        results = {}
        for crit, ckpt, ep, vd in [('best_val', 'best_val.pth', self.best_epoch, self.best_val),
                                   ('final_epoch', 'final.pth', cfg.epoch, self.history[-1]['val_dice'])]:
            self.model.load_state_dict(torch.load(os.path.join(self.out_dir, ckpt), map_location='cuda'))
            per_set = evaluate_all(self.model, cfg.test_path, DATASETS, cfg.trainsize)
            results[crit] = per_set
            append_row(cfg.ablation_log, self.run_id, cfg.step, cfg.tag, cfg.seed, crit, ep, vd,
                       per_set, config)
            logging.info(f'{crit} (ep {ep}): mDice={per_set["mean"]["dice"]:.4f} '
                         f'mIoU={per_set["mean"]["iou"]:.4f}')
        with open(os.path.join(self.out_dir, 'results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        return results


def str2bool(v):
    return str(v).lower() in ('1', 'true', 'yes', 'y')


def add_model_args(p):
    p.add_argument('--encoder', default='pvt_v2_b2')
    p.add_argument('--channel', type=int, default=64)
    p.add_argument('--prfe', default='none', choices=['cascade', 'parallel', 'none'])
    p.add_argument('--rates', default='1,3,5')
    p.add_argument('--prfe_conv', default='ds', choices=['ds', 'std'])
    p.add_argument('--prfe_residual', type=str2bool, default=True)
    p.add_argument('--assign', default='ours',
                   choices=['ours', 'osa_all', 'gfr_all', 'swap', 'priors_swap', 'none', 'shared_gfr'])
    p.add_argument('--use_bfe', type=str2bool, default=True)
    p.add_argument('--bfe_kernel', default='sobel', choices=['sobel', 'sobel_learn', 'learn', 'laplace'])
    p.add_argument('--bfe_desc', default='full', choices=['full', 'mag', 'dir'])
    p.add_argument('--bfe_gate', default='mul', choices=['mul', 'add'])
    p.add_argument('--use_sca', type=str2bool, default=True)
    p.add_argument('--sca_strip', type=int, default=7)
    p.add_argument('--sca_identity', type=str2bool, default=True)
    p.add_argument('--use_pf1', type=str2bool, default=True)
    p.add_argument('--use_pf2', type=str2bool, default=True)
    p.add_argument('--pf_mode', default='gate', choices=['gate', 'add', 'cat', 'scalar'])
    p.add_argument('--pf_shortcut', type=str2bool, default=True)
    p.add_argument('--decoder', default='cgd', choices=['cgd', 'nogate', 'plain'])
    p.add_argument('--deep_sup', type=str2bool, default=True)
    p.add_argument('--edge_branch', type=str2bool, default=True,
                   help='stride-4 X1 boundary branch with contour-supervised edge head')
    p.add_argument('--edge_bfe', type=str2bool, default=True, help='BFE inside the edge branch')
    p.add_argument('--edge_weight', type=float, default=1.0, help='edge loss weight (0 = unsupervised)')
    # residual scale; the remaining options are development variants (off in the paper)
    p.add_argument('--ls', type=str2bool, default=True,
                   help='LayerScale: near-zero-initialised residual scale on every refinement module')
    p.add_argument('--prfe_gc', type=str2bool, default=False, help='global-context branch in PRFE (PRFE is not used in the paper)')
    p.add_argument('--osa_v2', type=str2bool, default=False,
                   help='residual OSA variant (not used in the paper)')
    p.add_argument('--bgd', type=str2bool, default=False,
                   help='boundary-guided decoding variant (not used in the paper)')
    return p


def parse_args():
    p = argparse.ArgumentParser('Stage-aware polyp segmentation training')
    p.add_argument('--gpu', default='1')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--tag', default='final')
    p.add_argument('--step', default='paper')
    p.add_argument('--epoch', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--min_lr', type=float, default=1e-6)
    p.add_argument('--warmup_epochs', type=int, default=5)
    p.add_argument('--weight_decay', type=float, default=1e-4)
    p.add_argument('--backbone_lr_mult', type=float, default=0.1)
    p.add_argument('--batchsize', type=int, default=16)
    p.add_argument('--trainsize', type=int, default=352)
    p.add_argument('--clip', type=float, default=0.5)
    p.add_argument('--multiscale', dest='multiscale', action='store_true', default=True)
    p.add_argument('--no-multiscale', dest='multiscale', action='store_false')
    p.add_argument('--num_workers', type=int, default=6)
    p.add_argument('--amp', dest='amp', action='store_true', default=True)
    p.add_argument('--no-amp', dest='amp', action='store_false')
    p.add_argument('--augmentation', type=str2bool, default=True)
    p.add_argument('--aug', default='domain',
                   choices=['basic', 'domain', 'domain_zoom', 'domain_spec', 'domain_plus'])
    p.add_argument('--small_oversample', type=float, default=0.0,
                   help='extra sampling weight for images with polyp area < 5 %%')
    p.add_argument('--loss', default='structure', choices=['structure', 'structure_ftversky'])
    p.add_argument('--aux_weight', type=float, default=1.0)
    p.add_argument('--ema', type=float, default=0.999, help='EMA decay per step (0 = off)')
    add_model_args(p)
    p.add_argument('--val_frac', type=float, default=0.1)
    p.add_argument('--split_seed', type=int, default=42)
    p.add_argument('--train_path', default=f'{DEFAULT_ROOT}/TrainDataset')
    p.add_argument('--test_path', default=f'{DEFAULT_ROOT}/TestDataset')
    p.add_argument('--out_root', default='./runs')
    p.add_argument('--ablation_log', default='./results/ablation_log.csv')
    return p.parse_args()


def main():
    cfg = parse_args()
    results = Trainer(cfg).run()
    print('\n' + '=' * 84)
    print(f'{"criterion":<14}' + ''.join(f'{d[:11]:>12}' for d in DATASETS) + f'{"mDice":>9}{"mIoU":>8}')
    for crit, r in results.items():
        print(f'{crit:<14}' + ''.join(f'{r[d]["dice"]:>12.4f}' for d in DATASETS)
              + f'{r["mean"]["dice"]:>9.4f}{r["mean"]["iou"]:>8.4f}')
    print('=' * 84)


if __name__ == '__main__':
    main()
