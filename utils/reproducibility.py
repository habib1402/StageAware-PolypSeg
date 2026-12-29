"""
Seeding and determinism helpers.

Image and mask transforms are synchronised by a joint transform in
dataloader.py, which never touches the global RNGs, so the seeds set here hold
for the whole run.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False):
    """Seed python, numpy and torch. Returns the seed for logging."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # cudnn.deterministic costs throughput and, on this model, deformable
        # convolution has no deterministic kernel, so this is opt-in only.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True

    return seed


def worker_init_fn(worker_id: int):
    """Give each dataloader worker a distinct, run-dependent stream."""
    base = torch.initial_seed() % (2 ** 31)
    seed = (base + worker_id) % (2 ** 31)
    random.seed(seed)
    np.random.seed(seed)


def make_generator(seed: int) -> torch.Generator:
    """Generator controlling DataLoader shuffling order."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g
