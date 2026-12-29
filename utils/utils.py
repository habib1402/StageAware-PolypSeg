import math

import torch
import numpy as np

try:
    from thop import profile
    from thop import clever_format
except ImportError:  # thop is only needed by CalParams
    profile = clever_format = None


def clip_gradient(optimizer, grad_clip):
    """
    For calibrating misalignment gradient via cliping gradient technique
    :param optimizer:
    :param grad_clip:
    :return:
    """
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    """
    DEPRECATED -- retained only so old checkpoints/scripts still import cleanly.
    Do not use. Two defects:
      1. `init_lr` is ignored and the update is multiplicative on the *current*
         LR (`lr *= decay`), so the LR compounds toward zero instead of stepping
         down once per stage.
      2. As called in the original Train.py (decay_epoch=200 for a <=100 epoch
         budget) `epoch // decay_epoch` is always 0, so decay == 1.0 and the
         function was a no-op for the entire run.
    Use CosineWarmupScheduler instead.
    """
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = init_lr * decay


class CosineWarmupScheduler:
    """
    Per-iteration linear warmup followed by cosine annealing to `min_lr`.

    Stepped once per optimizer.step(). Note that with multi-scale training the
    optimizer steps once per scale, so `total_steps` must count
    epochs * batches_per_epoch * num_scales, not epochs * batches_per_epoch.

    Each param group is annealed relative to its own base LR, so this stays
    correct if discriminative (per-group) learning rates are introduced later.
    """

    def __init__(self, optimizer, total_steps, warmup_steps=0, min_lr=1e-6):
        if total_steps <= 0:
            raise ValueError('total_steps must be positive')
        self.optimizer = optimizer
        self.total_steps = int(total_steps)
        self.warmup_steps = int(max(0, min(warmup_steps, total_steps - 1)))
        self.min_lr = min_lr
        self.base_lrs = [g['lr'] for g in optimizer.param_groups]
        self.step_count = 0
        self._apply()

    def _scale(self):
        t = self.step_count
        if self.warmup_steps > 0 and t < self.warmup_steps:
            return (t + 1) / float(self.warmup_steps)
        progress = (t - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _apply(self):
        s = self._scale()
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            if self.warmup_steps > 0 and self.step_count < self.warmup_steps:
                group['lr'] = base * s
            else:
                group['lr'] = self.min_lr + (base - self.min_lr) * s

    def step(self):
        self.step_count += 1
        self._apply()

    def get_last_lr(self):
        return [g['lr'] for g in self.optimizer.param_groups]


class AvgMeter(object):
    def __init__(self, num=40):
        self.num = num
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
        self.losses = []

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
        self.losses.append(val)

    def show(self):
        return torch.mean(torch.stack(self.losses[np.maximum(len(self.losses)-self.num, 0):]))


def CalParams(model, input_tensor):
    """
    Usage:
        Calculate Params and FLOPs via [THOP](https://github.com/Lyken17/pytorch-OpCounter)
    Necessarity:
        from thop import profile
        from thop import clever_format
    :param model:
    :param input_tensor:
    :return:
    """
    flops, params = profile(model, inputs=(input_tensor,))
    flops, params = clever_format([flops, params], "%.3f")
    print('[Statistics Information]\nFLOPs: {}\nParams: {}'.format(flops, params))