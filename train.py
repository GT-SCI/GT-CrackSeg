import os

import einops
import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from utils.build import ensure_dir
from utils.lr_decay_scheduler import update_lr
from utils.metrics import (
    calculate_tp_fp_fn,
    compute_ods,
    compute_ois,
    dice_score,
    mean_iou,
    pixel_accuracy,
)


def train_model(logger, cfg, train_dataloader, val_dataloader, model, criterion, optimizer, scheduler, device):
    logger.critical(cfg)
    best_dice = 0.0

    # Only the main (rank 0) process logs and runs validation
    is_main = (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0

    use_custom_lr = cfg.get('scheduler', {}).get('name') == 'CustomLR'

    for i in range(cfg['train']['epochs']):
        # Makes GPUs get different data each epoch
        if isinstance(getattr(train_dataloader, 'sampler', None), DistributedSampler):
            train_dataloader.sampler.set_epoch(i)

        running_loss = 0.0
        training_step = 0

        # Only show progress bar on the main GPU
        pbar = tqdm(train_dataloader, desc=f'Epoch {i}') if is_main else train_dataloader

        if use_custom_lr:
            lr = update_lr(
                max_lr=float(cfg['scheduler']['args']['max_lr']), epoch=i, total_epochs=cfg['train']['epochs']
            )
            for group in optimizer.param_groups:
                group['lr'] = lr
            print(f'LR: {lr:.2e}')

        for batch in pbar:
            training_step += 1
            data, target, image_name = batch
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            pred = model(data)

            if hasattr(model, 'calculate_loss'):
                loss = model.calculate_loss(pred, target)
            else:
                loss = criterion(pred, target)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if is_main:
                pbar.set_description(f'Epoch {i} - Loss: {loss.item():.4f}')

        epoch_loss = running_loss / training_step

        if not use_custom_lr and scheduler is not None:
            scheduler.step()

        if is_main:
            logger.critical(f'Epoch {i}')
            logger.critical(f'Epoch loss: {epoch_loss}')
            print()

        if is_main and (i + 1) % cfg['train']['val_interval'] == 0:
            cur_metrics = validation(model, val_dataloader, device=device)
            logger.critical(cur_metrics)
            cur_dice = cur_metrics['Dice']
            if cur_dice > best_dice:
                best_dice = cur_dice
                torch.save(model.state_dict(), os.path.join(cfg['root_dir'], f'best_{cfg["model"]["name"]}.pth'))
                logger.critical(f'Epoch {i}: Best saved!')


@torch.no_grad()
def validation(model, dataloader, device='cuda', save_img=False, root_dir=None):
    # TODO (keyprocedure) optimize threshold range
    thresholds = np.arange(0.1, 0.91, 0.05).tolist()
    totals = {
        threshold: {'dice': 0.0, 'precision': 0.0, 'recall': 0.0, 'iou': 0.0, 'accuracy': 0.0, 'samples': 0}
        for threshold in thresholds
    }
    per_image_metrics = []

    model.eval()  # Set the model to evaluation mode

    for i, batch in enumerate(dataloader):
        images, masks, names = batch
        images, masks = images.to(device), masks.to(device)

        logits = model(images)  # (N, C, H, W)

        # Handle multiscale outputs by using the fused (last) prediction tensor for validation
        if isinstance(logits, (list, tuple)):
            logits = logits[-1]

        # If model outputs 2 channels: channel 0 = background, channel 1 = crack
        if logits.shape[1] == 2:
            # Convert to crack probability
            softmax_probs = torch.softmax(logits, dim=1)  # [B, 2, H, W]
            probs = softmax_probs[:, 1:2]
        else:
            # Single channel logits
            probs = torch.sigmoid(logits)

        # Store per-image metrics for OIS computation
        img_metrics = {threshold: {'precision': 0.0, 'recall': 0.0, 'dice': 0.0} for threshold in thresholds}

        # Sweep across all thresholds to collect performance metrics
        for threshold in thresholds:
            preds = (probs > threshold).float()
            tp, fp, fn, mask_sum, pred_sum = calculate_tp_fp_fn(preds, masks)

            if mask_sum > 0 and pred_sum > 0:
                dice_val = dice_score(preds, masks)
                precision_val = tp / (tp + fp)
                recall_val = tp / (tp + fn)
                iou_val = mean_iou(preds, masks)
                accuracy_val = pixel_accuracy(preds, masks)

                totals[threshold]['dice'] += dice_val
                totals[threshold]['precision'] += precision_val
                totals[threshold]['recall'] += recall_val
                totals[threshold]['iou'] += iou_val
                totals[threshold]['accuracy'] += accuracy_val

                img_metrics[threshold]['precision'] = precision_val
                img_metrics[threshold]['recall'] = recall_val
                img_metrics[threshold]['dice'] = dice_val
            elif pred_sum == 0 and mask_sum == 0:
                totals[threshold]['dice'] += 1
                totals[threshold]['precision'] += 1
                totals[threshold]['recall'] += 1
                totals[threshold]['iou'] += 1
                totals[threshold]['accuracy'] += 1

                img_metrics[threshold]['precision'] = 1.0
                img_metrics[threshold]['recall'] = 1.0
                img_metrics[threshold]['dice'] = 1.0

            totals[threshold]['samples'] += 1

        per_image_metrics.append(img_metrics)

        if save_img:
            img_np = np.array(images.squeeze(0).permute(1, 2, 0).numpy(force=True))
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            mean = einops.repeat(mean, 'c -> h w c', h=1, w=1)
            std = einops.repeat(std, 'c -> h w c', h=1, w=1)
            img_np = np.array((img_np * std + mean) * 255, dtype=np.uint8)
            gt_np = np.array(masks.squeeze().numpy(force=True) * 255, dtype=np.uint8)

            # Find the threshold with the highest Dice score (so far) to use for this image
            best_threshold = max(thresholds, key=lambda threshold: dataset_avg(totals, threshold, 'dice'))
            best_preds = (probs > best_threshold).float()
            pred_np = best_preds.squeeze().numpy(force=True)

            intersection = np.logical_and(pred_np, gt_np)
            fp = (pred_np - intersection * 1) == 1
            fn = (gt_np / 255 - intersection * 1) == 1
            pred_np = np.zeros(img_np.shape)
            pred_np[intersection, :] = 255
            pred_np[fp, 0] = 255
            pred_np[fn, 2] = 255

            img_pil = Image.fromarray(img_np)
            gt_pil = Image.fromarray(gt_np)
            pred_pil = Image.fromarray(pred_np.astype(np.uint8))

            ensure_dir(os.path.join(root_dir, 'img'))
            img_pil.save(os.path.join(root_dir, 'img', f'{names[0]}_input.jpg'))
            gt_pil.save(os.path.join(root_dir, 'img', f'{names[0]}_gt.jpg'))
            pred_pil.save(os.path.join(root_dir, 'img', f'{names[0]}_pred.jpg'))

    # Find the threshold with the highest Dice score
    best_threshold = max(thresholds, key=lambda threshold: dataset_avg(totals, threshold, 'dice'))

    # Compute ODS and OIS metrics
    ods_f1 = compute_ods(totals, best_threshold)
    ois_f1 = compute_ois(per_image_metrics, best_threshold)

    metrics_summary = {
        'Dice': dataset_avg(totals, best_threshold, 'dice'),
        'Precision': dataset_avg(totals, best_threshold, 'precision'),
        'Recall': dataset_avg(totals, best_threshold, 'recall'),
        'IoU': dataset_avg(totals, best_threshold, 'iou'),
        'ODS': ods_f1,
        'OIS': ois_f1,
        # "Pixel Accuracy": dataset_avg(totals, best_threshold, "accuracy"),
        # "Threshold": best_threshold,
    }

    model.train()

    # Print metrics summary
    for key, value in metrics_summary.items():
        print(f'{key + ":":<16}{value:.4f}')
    print()

    return metrics_summary


def dataset_avg(totals, threshold, metric):
    """Return the metric value for a given threshold, calculated across all batches in the dataset."""
    return totals[threshold][metric] / totals[threshold]['samples']
