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
    parser.add_argument("--dataset", type=str, default="deepcrack")
    parser.add_argument("--loss", type=str, default="dice")

    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    # Normalize and validate model key
    args.model = args.model.lower()
    if args.model not in cfg["models"]:
        supported_models = ", ".join(cfg["models"])
        parser.error(
            f"'{args.model}' is not a currently supported model\n"
            f"supported models: {supported_models}"
        )
    # Select model config
    cfg["model"] = cfg["models"][args.model]


    # Normalize and validate loss key
    args.loss = args.loss.lower()
    if "loss" not in cfg or args.loss not in cfg["loss"]:
        supported_losses = ", ".join(cfg.get("loss", {}).keys())
        parser.error(
            f"'{args.loss}' is not a currently supported loss\n"
            f"supported losses: {supported_losses or '(none found in YAML)'}"
        )
    #Select loss config
    cfg["loss"] = cfg["loss"][args.loss]
    
    # Normalize and validate dataset key
    args.dataset = args.dataset.lower()
    if args.dataset not in cfg["datasets"]:
        supported_datasets = ", ".join(cfg["datasets"])
        parser.error(
            f"'{args.dataset}' is not a currently supported dataset\n"
            f"supported datasets: {supported_datasets}"
        )
    # Select dataset config
    cfg["dataset"] = cfg["datasets"][args.dataset]

    train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler = build_from_cfg(cfg)
    
    logger = init_logging_logger(cfg)

    train_model(logger, cfg, train_dataloader, val_dataloader, model, criterion, optimizer, scheduler, device=get_device(cfg["device"]))
    
    test_model(logger, cfg, test_dataloader, model, get_device(cfg["device"]))

if __name__ == "__main__":
    main()
