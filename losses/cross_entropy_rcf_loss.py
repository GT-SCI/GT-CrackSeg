import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyRCFLoss(nn.Module):
    def forward(self, prediction, label):
        label = label.float()
        mask = label.clone()

        num_positive = (mask == 1).sum().float()
        num_negative = (mask == 0).sum().float()

        mask[mask == 1] = 1.0 * num_negative / (num_positive + num_negative)
        mask[mask == 0] = 1.1 * num_positive / (num_positive + num_negative)
        mask[mask == 2] = 0

        weights = [0.5, 0.75, 1.0, 0.75, 0.5, 1.0]
        total_loss = 0

        # Compute BCE for each prediction tensor (sides 1-5 and fused)
        for pred, weight in zip(prediction, weights):
            pred = torch.sigmoid(pred)
            cost = F.binary_cross_entropy(
                pred.float(), label, weight=mask, reduction="none"
            )
            total_loss += cost.sum() * weight

        # Normalize loss
        return total_loss / (num_positive + num_negative)
