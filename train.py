import torch
from tqdm import tqdm
import logging
import os
import einops
import numpy as np
from PIL import Image
from utils import *

def train_model(logger, cfg, train_dataloader, val_dataloader, model, criterion, optimizer, scheduler, device):
    
    logger.critical(cfg)
    
    running_loss = 0
    training_step = 0
    best_dice = 0.0
    model.to(device)
    for i in range(cfg["train"]["epochs"]):
        print(f"Epoch {i}: ")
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

            running_loss = running_loss+loss.item()
        epoch_loss = running_loss/training_step
        scheduler.step()

        logger.critical(f"Epoch {i}")
        logger.critical(f"Epoch loss: {epoch_loss}")
        
        if (i+1)%cfg["train"]["val_interval"] == 0:
            cur_metrics = validation(model.eval(), val_dataloader)
            logger.critical(cur_metrics)
            cur_dice = cur_metrics["Dice"]
            if cur_dice > best_dice:
                best_dice = cur_dice
                torch.save(model.state_dict(), os.path.join(cfg["root_dir"], f'best_{cfg["model"]["name"]}.pth'))
                logger.critical(f"Epoch {i}: Best saved!")
                
@torch.no_grad()
def validation(model, dataloader, device="cuda", save_img=False, root_dir=None):
    model.eval()  # Set the model to evaluation mode
    
    total_iou = 0.0
    total_dice = 0.0
    total_samples = 0
    total_accuracy = 0.0
    total_recall = 0.0
    total_precision = 0.0
    total_fp_precentage = 0.0
    total_nocrack_sample = 0.0
    
    for i, batch in enumerate(dataloader):

        images, masks, names = batch
        images, masks = images.to(device), masks.to(device)

        logits = model(images)  # (N, C, H, W)

        # Handle multiscale outputs, use fused prediction tensor for validation
        if isinstance(logits, (list, tuple)):
            logits = logits[-1]

        # preds = torch.argmax(logits, dim=1) 
        preds = (logits > 0.5).float()

        if save_img:
            img_np = np.array(images.squeeze(0).permute(1, 2, 0).numpy(force=True))
            mean=np.array([0.485, 0.456, 0.406])
            std=np.array([0.229, 0.224, 0.225])
            mean = einops.repeat(mean, 'c -> h w c', h=1, w=1)
            std = einops.repeat(std, 'c -> h w c', h=1, w=1)
            img_np = np.array((img_np*std+mean)*255, dtype=np.uint8)
            gt_np = np.array(masks.squeeze().numpy(force=True)*255, dtype=np.uint8)
            pred_np = preds.squeeze().numpy(force=True)

            intersection = np.logical_and(pred_np, gt_np)
            fp = (pred_np-intersection*1)==1
            fn = (gt_np/255-intersection*1)==1
            pred_np = np.zeros(img_np.shape)
            pred_np[intersection,:] = 255
            pred_np[fp,0] = 255
            pred_np[fn,2] = 255

            img_pil = Image.fromarray(img_np)
            gt_pil = Image.fromarray(gt_np)
            pred_pil = Image.fromarray(pred_np.astype(np.uint8))

            ensure_dir(os.path.join(root_dir, 'img'))
            img_pil.save(os.path.join(root_dir, 'img', f'{names[0]}_input.jpg'))
            gt_pil.save(os.path.join(root_dir, 'img', f'{names[0]}_gt.jpg'))
            pred_pil.save(os.path.join(root_dir, 'img', f'{names[0]}_pred.jpg'))


        tp, fp, fn, mask_sum, pred_sum = calculate_tp_fp_fn(preds, masks)
        
        if mask_sum > 0 and pred_sum > 0:

            total_iou += mean_iou(preds, masks)  
            total_dice += dice_score(preds, masks) 
            total_accuracy += pixel_accuracy(preds, masks)
            
            total_recall += (tp / (tp + fn))
            total_precision += (tp / (tp + fp))
            
            # if tp + fp == 0:
            #     total_precision += 1.0 if fp == 0 else 0.0
            # else:
            #     total_precision += (tp / (tp + fp))
                
        elif pred_sum > 0 and mask_sum == 0:
            pass
        elif pred_sum == 0 and mask_sum == 0:
            total_iou += 1 
            total_dice += 1 
            total_accuracy += 1
            total_recall += 1
            total_precision += 1
        elif pred_sum > 0 and mask_sum > 0:
            pass
            
        total_samples += 1

    metrics = {
        "IoU": total_iou / total_samples,
        "Precision": total_precision / total_samples,
        "Recall": total_recall / total_samples,
        "Dice": total_dice / total_samples,
        # "Pixel Accuracy": total_accuracy / total_samples,
        # "FP Number": total_fp_precentage / (total_nocrack_sample+1e-5),
    }

    model.train()
    print(metrics)
    
    return metrics