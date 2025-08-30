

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
