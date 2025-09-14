import argparse
import yaml
from utils import *
from train import *
from test import *
import os
import time

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str, default="configs/test.yaml")
    parser.add_argument("--model", type=str, default="ResUnet")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    # Validate model key
    if args.model not in cfg["models"]:
        parser.error(f"{args.model} is not currently supported. \nSupported models: {list(cfg.get("models"))}")

    # Select model config
    cfg["model"] = cfg["models"][args.model]

    train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler = build_from_cfg(cfg)
    
    logger = init_logging_logger(cfg)

    train_model(logger, cfg, train_dataloader, val_dataloader, model, criterion, optimizer, scheduler, device=get_device(cfg["device"]))
    
    test_model(logger, cfg, test_dataloader, model, get_device(cfg["device"]))

if __name__ == "__main__":
    main()
