from tqdm import tqdm
import einops
from PIL import Image
from utils import *


def train_model(logger, cfg, train_dataloader, val_dataloader, model, criterion, optimizer, scheduler, device):
    logger.critical(cfg)

    running_loss = 0
    training_step = 0
    best_dice = 0.0
    model.to(device)

    total_epochs = cfg["train"]["epochs"]
    for i in range(total_epochs):
        print(f"Epoch {i}: ")

        # TODO wire in update_lr conditionally for CrackFormerII and CrackTree dataset
        lr = update_lr(max_lr=5e-5, epoch=i, total_epochs=total_epochs)
        for group in optimizer.param_groups:
            group["lr"] = lr
        print(f"LR: {lr:.2e}")

        for batch in tqdm(train_dataloader):
            training_step += 1
            data, target, _ = batch
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            pred = model(data)

            if hasattr(model, "calculate_loss"):
                loss = model.calculate_loss(pred, target)
            else:
                loss = criterion(pred, target)

            loss.backward()
            optimizer.step()
            running_loss = running_loss + loss.item()

        epoch_loss = running_loss / training_step
        # scheduler.step() # TODO wire in update_lr conditionally for CrackFormerII and CrackTree dataset

        logger.critical(f"Epoch {i}")
        logger.critical(f"Epoch loss: {epoch_loss}")

        if (i + 1) % cfg["train"]["val_interval"] == 0:
            cur_metrics = validation(model.eval(), val_dataloader)
            logger.critical(cur_metrics)
            cur_dice = cur_metrics["Dice"]
            if cur_dice > best_dice:
                best_dice = cur_dice
                torch.save(model.state_dict(), os.path.join(cfg["root_dir"], f'best_{cfg["model"]["name"]}.pth'))
                logger.critical(f"Epoch {i}: Best saved!")


@torch.no_grad()
def validation(model, dataloader, device="cuda", save_img=False, root_dir=None):
    # TODO (@keyprocedure) create better thresholds
    thresholds = [0.10, 0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
    totals = {threshold: {"dice": 0.0, "precision": 0.0, "recall": 0.0, "iou": 0.0, "accuracy": 0.0, "samples": 0}
              for threshold in thresholds
              }

    model.eval()  # Set the model to evaluation mode

    for i, batch in enumerate(dataloader):
        images, masks, names = batch
        images, masks = images.to(device), masks.to(device)

        logits = model(images)  # (N, C, H, W)

        # Handle multiscale outputs by using the fused (last) prediction tensor for validation
        if isinstance(logits, (list, tuple)):
            logits = logits[-1]

        probs = torch.sigmoid(logits)

        # Sweep across all thresholds to collect performance metrics
        for threshold in thresholds:
            preds = (probs > threshold).float()
            tp, fp, fn, mask_sum, pred_sum = calculate_tp_fp_fn(preds, masks)

            if mask_sum > 0 and pred_sum > 0:
                totals[threshold]["dice"] += dice_score(preds, masks)
                totals[threshold]["precision"] += (tp / (tp + fp))
                totals[threshold]["recall"] += (tp / (tp + fn))
                totals[threshold]["iou"] += mean_iou(preds, masks)
                totals[threshold]["accuracy"] += pixel_accuracy(preds, masks)
            elif pred_sum == 0 and mask_sum == 0:
                totals[threshold]["dice"] += 1
                totals[threshold]["precision"] += 1
                totals[threshold]["recall"] += 1
                totals[threshold]["iou"] += 1
                totals[threshold]["accuracy"] += 1
            totals[threshold]["samples"] += 1

        if save_img:
            img_np = np.array(images.squeeze(0).permute(1, 2, 0).numpy(force=True))
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            mean = einops.repeat(mean, 'c -> h w c', h=1, w=1)
            std = einops.repeat(std, 'c -> h w c', h=1, w=1)
            img_np = np.array((img_np * std + mean) * 255, dtype=np.uint8)
            gt_np = np.array(masks.squeeze().numpy(force=True) * 255, dtype=np.uint8)

            # Find the threshold with the highest average Dice score (so far) to use for this image
            best_threshold = max(thresholds, key=lambda threshold: avg(totals, threshold, "dice"))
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

    # Find the threshold with the highest average Dice score
    best_threshold = max(thresholds, key=lambda threshold: avg(totals, threshold, "dice"))

    metrics_summary = {
        "Dice": avg(totals, best_threshold, "dice"),
        "Precision": avg(totals, best_threshold, "precision"),
        "Recall": avg(totals, best_threshold, "recall"),
        "IoU": avg(totals, best_threshold, "iou"),
        "Pixel Accuracy": avg(totals, best_threshold, "accuracy"),
        "Threshold": best_threshold,
    }

    model.train()

    # Print metrics summary
    for key, value in metrics_summary.items():
        print(f"{key + ':':<16}{value:.4f}")
    print()

    return metrics_summary


def avg(totals, threshold, metric):
    """Compute the average score of a metric at a given threshold."""
    return totals[threshold][metric] / max(totals[threshold]["samples"], 1)
