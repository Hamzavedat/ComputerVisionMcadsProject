"""Model factory and loss functions for baseline segmentation models."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def get_model(
    model_name: str,
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Create a segmentation model from segmentation_models_pytorch."""
    model_dict = {
        "unet": smp.Unet,
        "unetpp": smp.UnetPlusPlus,
        "deeplabv3p": smp.DeepLabV3Plus,
        "fpn": smp.FPN,
        "manet": smp.MAnet,
    }

    if model_name not in model_dict:
        raise ValueError(
            f"Bilinmeyen model: {model_name}. "
            f"Seçenekler: {list(model_dict.keys())}"
        )

    model = model_dict[model_name](
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'=' * 60}")
    print(f"Model: {model_name.upper()}")
    print(f"Encoder: {encoder_name} (weights: {encoder_weights})")
    print(f"Toplam parametreler: {total_params:,}")
    print(f"Eğitilebilir parametreler: {trainable_params:,}")
    print(f"{'=' * 60}\n")

    return model


def get_all_models(encoder_name="resnet34"):
    """Return all supported baseline models."""
    models = {}
    for name in ["unet", "unetpp", "deeplabv3p", "fpn", "manet"]:
        models[name] = get_model(name, encoder_name=encoder_name)
    return models


class DiceBCELoss(nn.Module):
    """Dice + Binary Cross Entropy loss."""

    def __init__(self, dice_weight=0.5, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, predictions, targets):
        bce_loss = F.binary_cross_entropy_with_logits(predictions, targets)
        predictions_sigmoid = torch.sigmoid(predictions)
        predictions_flat = predictions_sigmoid.view(-1)
        targets_flat = targets.view(-1)

        intersection = (predictions_flat * targets_flat).sum()
        dice = (2.0 * intersection + self.smooth) / (
            predictions_flat.sum() + targets_flat.sum() + self.smooth
        )
        dice_loss = 1.0 - dice

        return self.dice_weight * dice_loss + self.bce_weight * bce_loss


class IoULoss(nn.Module):
    """IoU (Jaccard) loss."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        predictions = torch.sigmoid(predictions)
        predictions_flat = predictions.view(-1)
        targets_flat = targets.view(-1)

        intersection = (predictions_flat * targets_flat).sum()
        total = predictions_flat.sum() + targets_flat.sum()
        union = total - intersection

        iou = (intersection + self.smooth) / (union + self.smooth)
        return 1.0 - iou


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    x = torch.randn(2, 3, 256, 256).to(device)
    for name in ["unet", "unetpp", "deeplabv3p", "fpn", "manet"]:
        model = get_model(name).to(device)
        with torch.no_grad():
            out = model(x)
        print(f"  {name}: input {x.shape} -> output {out.shape}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
