

def calculate_tp_fp_fn(preds, masks):
    cls = 1
    pred_cls = (preds == cls)
    mask_cls = (masks == cls)
    tp = (pred_cls&mask_cls).sum().item()
    fp = (pred_cls&(~mask_cls)).sum().item()
    fn = ((~pred_cls)&mask_cls).sum().item()

    mask_sum = mask_cls.sum().item()
    preds_sum = pred_cls.sum().item()

    return tp, fp, fn, mask_sum, preds_sum

def mean_iou(preds, masks, num_classes=1):
    iou = 0.0
    cls = 1
    pred_cls = (preds == cls)
    mask_cls = (masks == cls)

    if mask_cls.sum().item() == 0:
        iou = 1.0 if pred_cls.sum().item() == 0 else 0.0
    else:
        intersection = (pred_cls & mask_cls).sum().item()
        union = (pred_cls | mask_cls).sum().item()
        if union > 0:
            iou += intersection / union
    return iou / num_classes

def dice_score(preds, masks, num_classes=1):
    dice = 0.0
    cls = 1
    pred_cls = (preds == cls)
    mask_cls = (masks == cls)

    if mask_cls.sum().item() == 0:
        dice = 1.0 if pred_cls.sum().item() == 0 else 0.0
    else:
        intersection = (pred_cls & mask_cls).sum().item()
        dice += (2 * intersection) / (pred_cls.sum().item() + mask_cls.sum().item() + 1e-6)
    return dice / num_classes

def pixel_accuracy(preds, masks):
    cls = 1
    pred_cls = (preds == cls)
    mask_cls = (masks == cls)
    intersection = (pred_cls & mask_cls).sum().item()
    total = mask_cls.sum().item()

    if total == 0:
        return 1.0 if pred_cls.sum().item() == 0 else 0.0
    else:
        return intersection / total if total>0 else 0.0
        
def f1_score(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def compute_ods(totals, thresholds):
    best_f1 = 0.0
    best_threshold = thresholds[0]
    
    for threshold in thresholds:
        if totals[threshold]["samples"] == 0:
            continue
        avg_precision = totals[threshold]["precision"] / totals[threshold]["samples"]
        avg_recall = totals[threshold]["recall"] / totals[threshold]["samples"]
        f1 = f1_score(avg_precision, avg_recall)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_f1

def compute_ois(per_image_metrics, thresholds):
    total_f1 = 0.0
    num_images = len(per_image_metrics)
    
    for img_metrics in per_image_metrics:
        best_f1 = 0.0
        for threshold in thresholds:
            precision = img_metrics[threshold]["precision"]
            recall = img_metrics[threshold]["recall"]
            f1 = f1_score(precision, recall)
            if f1 > best_f1:
                best_f1 = f1
        total_f1 += best_f1
        
    return total_f1 / num_images if num_images > 0 else 0.0
