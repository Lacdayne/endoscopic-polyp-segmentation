#losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Dice Loss cho binary segmentation"""
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = inputs.float()
        targets = targets.float() / 255.0 if targets.max() > 1 else targets.float()  # ✅ scale về [0,1]

        if inputs.shape != targets.shape:
            targets = F.interpolate(targets, size=inputs.shape[2:], mode='nearest')

        probs = torch.sigmoid(inputs)
        probs = probs.contiguous().view(probs.shape[0], -1)
        targets = targets.contiguous().view(targets.shape[0], -1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2. * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        dice_loss = 1 - dice.mean()
        return torch.clamp(dice_loss, 0, 1)


class BCE_DICE(nn.Module):
    """Kết hợp BCE + Dice"""
    def __init__(self, bce_weight=0.5, smooth=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth)
        self.bce_weight = bce_weight

    def forward(self, inputs, targets):
        inputs = inputs.float()
        targets = targets.float() / 255.0 if targets.max() > 1 else targets.float()  # ✅ scale

        # clamp logit để tránh overflow sigmoid
        inputs = torch.clamp(inputs, -30, 30)

        if inputs.shape != targets.shape:
            targets = F.interpolate(targets, size=inputs.shape[2:], mode='nearest')

        bce_loss = self.bce(inputs, targets)
        dice_loss = self.dice(inputs, targets)
        total_loss = self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss

        if torch.isnan(total_loss) or total_loss.item() < 0:
            print(f"⚠️ Warning: unexpected loss value (BCE={bce_loss.item():.4f}, DICE={dice_loss.item():.4f})")

        return total_loss
