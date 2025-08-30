import random
import torch
from torch.utils.data import DataLoader
import importlib
import os
import datasets
import models
import losses
import numpy as np
import logging
import time

def build_from_cfg(cfg):
    # Dataset
    ds_cls = getattr(datasets, cfg["dataset"].get("cls_name", "CrackDataset"))
    training_data = ds_cls(cfg["dataset"], 'Train')
    val_data = ds_cls(cfg["dataset"], 'Val')
    test_data = ds_cls(cfg["dataset"], 'Test')
    train_dataloader = DataLoader(training_data, batch_size=cfg["train"]["batch_size"], shuffle=True, drop_last=True)
    test_dataloader = DataLoader(test_data, batch_size=1, shuffle=False)
    val_dataloader = DataLoader(val_data, batch_size=1, shuffle=False)
    # Model
    model_cls = getattr(models, cfg["model"]["name"])
    model = model_cls(**cfg["model"].get("args", {}))
    # Loss
    loss_cls = getattr(losses, cfg["loss"]["name"])
    criterion = loss_cls(**cfg["loss"].get("args", {}))
    # Optimizer
    opt_mod = importlib.import_module("torch.optim")
    opt_cls = getattr(opt_mod, cfg["optimizer"]["name"])
    optimizer = opt_cls(model.parameters(), **cfg["optimizer"].get("args", {}))
    # Scheduler
    scheduler = None
    if cfg.get("scheduler", {}).get("name"):
        sch_mod = importlib.import_module("torch.optim.lr_scheduler")
        sch_cls = getattr(sch_mod, cfg["scheduler"]["name"])
        scheduler = sch_cls(optimizer, **cfg["scheduler"].get("args", {}))
        
    return train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def ensure_dir(dir: str):
    os.makedirs(dir, exist_ok=True)

def get_device(device_cfg: str) -> torch.device:
    if device_cfg == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    
    return torch.device("cpu")

def init_logging_logger(cfg):
    millisec = int(round(time.time() * 1000))
    cfg["root_dir"] = os.path.join('logs', f'{cfg["model"]["name"]}_{cfg["dataset"]["name"]}', str(millisec))
    ensure_dir(cfg["root_dir"])
    logging.basicConfig(filename=os.path.join(cfg["root_dir"], "training.log"),
            format='%(asctime)s %(message)s',
            filemode='w')
    logger = logging.getLogger('PIL')
    logger.setLevel(logging.WARNING)
    
    return logger