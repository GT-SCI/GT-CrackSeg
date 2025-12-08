import importlib
import logging
import os
import random
import time

import numpy as np
import torch
from mmengine.optim.scheduler.lr_scheduler import PolyLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

import datasets
import losses
import models


def build_from_cfg(cfg):
    # Model
    model_cls = getattr(models, cfg['model']['name'])
    model = model_cls(**cfg['model'].get('args', {}))

    # Get model image size (default 512)
    img_size = cfg['model'].get('args', {}).get('img_size', 512)

    # Dataset
    ds_cls = getattr(datasets, cfg['dataset'].get('cls_name', 'CrackDataset'))
    training_data = ds_cls(cfg['dataset'], 'Train', img_size=img_size)
    val_data = ds_cls(cfg['dataset'], 'Val', img_size=img_size)
    test_data = ds_cls(cfg['dataset'], 'Test', img_size=img_size)

    # In multi-GPU mode, DistributedSampler splits data across GPUs
    # In single-GPU mode, just shuffle normally
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        train_sampler = DistributedSampler(training_data)
    else:
        train_sampler = None

    train_dataloader = DataLoader(
        training_data,
        batch_size=cfg['train']['batch_size'],
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        drop_last=True,
    )
    test_dataloader = DataLoader(test_data, batch_size=1, shuffle=False)
    val_dataloader = DataLoader(val_data, batch_size=1, shuffle=False)

    # Loss
    loss_cls = getattr(losses, cfg['loss']['name'])
    criterion = loss_cls(**cfg['loss'].get('args', {}))

    # Optimizer
    opt_mod = importlib.import_module('torch.optim')
    opt_cls = getattr(opt_mod, cfg['optimizer']['name'])
    optimizer = opt_cls(model.parameters(), **cfg['optimizer'].get('args', {}))

    # Scheduler
    scheduler = None
    if cfg.get('scheduler', {}).get('name'):
        scheduler_name = cfg['scheduler']['name']
        scheduler_args = cfg['scheduler'].get('args', {})

        # Use PolyLR from mmengine if specified, otherwise load standard torch scheduler
        if scheduler_name == 'PolyLR':
            scheduler = PolyLR(
                optimizer,
                eta_min=float(scheduler_args.get('min_lr', 1e-6)),
                begin=int(scheduler_args.get('start_epoch', 0)),
                end=cfg['train']['epochs'],
            )
        else:
            scheduler_module = importlib.import_module('torch.optim.lr_scheduler')
            scheduler_cls = getattr(scheduler_module, scheduler_name)
            scheduler = scheduler_cls(optimizer, **scheduler_args)

    return train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(dir: str):
    os.makedirs(dir, exist_ok=True)


def get_device(device_cfg: str) -> torch.device:
    if device_cfg == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')

    return torch.device('cpu')


def init_logging_logger(cfg):
    millisec = int(round(time.time() * 1000))
    cfg['root_dir'] = os.path.join('logs', f'{cfg["model"]["name"]}_{cfg["dataset"]["name"]}', str(millisec))
    ensure_dir(cfg['root_dir'])
    logging.basicConfig(
        filename=os.path.join(cfg['root_dir'], 'training.log'), format='%(asctime)s %(message)s', filemode='w'
    )
    logger = logging.getLogger('PIL')
    logger.setLevel(logging.WARNING)

    return logger
