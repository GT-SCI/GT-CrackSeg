import torch
from tqdm import tqdm
import logging
import os
import einops
import numpy as np
from PIL import Image
from utils import *
from train import validation

def test_model(logger, cfg, test_dataloader, model, device):
    model.load_state_dict(torch.load(os.path.join(cfg["root_dir"], f'best_{cfg["model"]["name"]}.pth'), weights_only=True))
    logger.critical("Evaluating the best model...")
    best_metrics = validation(model.eval(), test_dataloader, device, True, cfg["root_dir"])
    logger.critical(best_metrics)