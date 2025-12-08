import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP

from evaluate import test_model
from train import train_model
from utils.build import build_from_cfg, get_device, init_logging_logger, set_seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str, default='deeplabv3.yml')
    parser.add_argument('--dataset', type=str, default='deepcrack')
    parser.add_argument('--loss', type=str, default='dice')
    args = parser.parse_args()

    # Build the path to the config file
    root = Path(__file__).parent

    # Normalize and validate config file exists
    args.config = args.config.lower()
    config_path = root.joinpath('configs', args.config)

    if not config_path.exists():
        available_configs = [f.name for f in root.joinpath('configs').glob('*.yml')]
        supported_configs = ', '.join(available_configs)
        parser.error(f"'{args.config}' is not a valid config file\nsupported configs: {supported_configs}")

    with open(config_path, 'r') as config_file:
        cfg = yaml.safe_load(config_file)

    set_seed(cfg['seed'])

    # Select model from config
    models_block = cfg.get('models', {})
    model_key = next(iter(models_block))
    cfg['model'] = models_block[model_key]

    # Normalize and validate loss key
    loss_block = cfg.get('loss', {})
    keys = list(loss_block.keys())
    requested = args.loss.lower()

    if requested in keys:
        cfg['loss'] = loss_block[requested]
    elif len(keys) == 1:
        cfg['loss'] = loss_block[keys[0]]
    else:
        parser.error(f"Invalid loss '{args.loss}'. Supported: {', '.join(keys)}")

    # Normalize and validate dataset key
    args.dataset = args.dataset.lower()
    if args.dataset not in cfg['datasets']:
        supported_datasets = ', '.join(cfg['datasets'])
        parser.error(f"'{args.dataset}' is not a currently supported dataset\nsupported datasets: {supported_datasets}")

    # Select dataset config
    cfg['dataset'] = cfg['datasets'][args.dataset]

    # Initialize distributed training if launched with torchrun
    if 'RANK' in os.environ:
        dist.init_process_group(backend='nccl')
        local_rank = int(os.environ['LOCAL_RANK'])
        device = torch.device(f'cuda:{local_rank}')
    else:
        device = get_device(cfg['device'])

    # Build objects
    train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler = build_from_cfg(cfg)

    # Wrap the model for multi GPU training
    model.to(device)
    if dist.is_initialized():
        model = DDP(
            model,
            device_ids=[device.index],
            find_unused_parameters=True,
        )

    logger = init_logging_logger(cfg)

    train_model(
        logger,
        cfg,
        train_dataloader,
        val_dataloader,
        model,
        criterion,
        optimizer,
        scheduler,
        device=device,
    )

    print('Evaluation Results:')
    test_model(logger, cfg, test_dataloader, model, device)


if __name__ == '__main__':
    main()
