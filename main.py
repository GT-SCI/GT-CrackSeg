import argparse
from pathlib import Path

import yaml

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
    config_path = root.joinpath("configs", args.config)

    if not config_path.exists():
        available_configs = [f.name for f in root.joinpath("configs").glob("*.yaml")]
        supported_configs = ", ".join(available_configs)
        parser.error(
            f"'{args.config}' is not a valid config file\n"
            f"supported configs: {supported_configs}"
        )

    with open(config_path, 'r') as config_file:
        cfg = yaml.safe_load(config_file)

    set_seed(cfg['seed'])

    # Select model from config
    models_block = cfg.get('models', {})
    model_key = next(iter(models_block))
    cfg['model'] = models_block[model_key]

    # Normalize and validate loss key
    args.loss = args.loss.lower()
    if 'loss' not in cfg or args.loss not in cfg['loss']:
        supported_losses = ', '.join(cfg.get('loss', {}).keys())
        parser.error(
            f"'{args.loss}' is not a currently supported loss\n"
            f'supported losses: {supported_losses or "(none found in YML)"}'
        )

    # Select loss config
    cfg['loss'] = cfg['loss'][args.loss]

    # Normalize and validate dataset key
    args.dataset = args.dataset.lower()
    if args.dataset not in cfg['datasets']:
        supported_datasets = ', '.join(cfg['datasets'])
        parser.error(f"'{args.dataset}' is not a currently supported dataset\nsupported datasets: {supported_datasets}")

    # Select dataset config
    cfg['dataset'] = cfg['datasets'][args.dataset]

    train_dataloader, test_dataloader, val_dataloader, model, criterion, optimizer, scheduler = build_from_cfg(cfg)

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
        device=get_device(cfg['device']),
    )

    print('Evaluation Results:')
    test_model(logger, cfg, test_dataloader, model, get_device(cfg['device']))


if __name__ == '__main__':
    main()
