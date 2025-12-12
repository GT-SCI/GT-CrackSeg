import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, target, softmax: bool = True):
        """
        logits: [B, C, H, W]
        target: [B, H, W] (class indices) or [B, C, H, W] (one-hot)
        """
        if softmax:
            probs = F.softmax(logits, dim=1)
        else:
            probs = torch.sigmoid(logits)

        if target.dim() == 3:
            target_one_hot = F.one_hot(target.long(), num_classes=self.num_classes)  # [B,H,W,C]
            target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # [B,C,H,W]
        else:
            target_one_hot = target.float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_one_hot, dims)
        cardinality = torch.sum(probs + target_one_hot, dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss = 1.0 - dice
        return loss.mean()


class CrackSAMLoss(nn.Module):
    def __init__(self, num_classes: int = 1, dice_weight: float = 0.8):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(num_classes + 1)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        # target: [B, 1, H, W] or [B, H, W]
        if target.dim() == 4 and target.size(1) == 1:
            target = target[:, 0]  # -> [B, H, W]

        loss_ce = self.ce(logits, target.long())
        loss_dice = self.dice(logits, target, softmax=True)
        return (1.0 - self.dice_weight) * loss_ce + self.dice_weight * loss_dice
