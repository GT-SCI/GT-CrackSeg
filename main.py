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
    parser.add_argument("--model", type=str, default="resunet")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    # Normalize and validate model key
    args.model = args.model.lower()
    cfg["models"] = cfg["models"]
    if args.model not in cfg["models"]:
        supported_models = ", ".join(cfg["models"])
        parser.error(
            f"'{args.model}' is not a currently supported model\n"
            f"supported models: {supported_models}"
        )

    # Select model config
    cfg["model"] = cfg["models"][args.model]

    train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler = build_from_cfg(cfg)
    
    logger = init_logging_logger(cfg)

    train_model(logger, cfg, train_dataloader, val_dataloader, model, criterion, optimizer, scheduler, device=get_device(cfg["device"]))
    
    test_model(logger, cfg, test_dataloader, model, get_device(cfg["device"]))

if __name__ == "__main__":
    main()
