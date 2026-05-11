"""Single-image evaluation script."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

from dataset import _load_mask, _load_rgb
from metrics import compute_all_metrics
from models import get_model


MODEL_NAME = "unetpp"
ENCODER = "resnet18"
CHECKPOINT_PATH = r"results_final_resize/monuseg/unetpp/best_model.pth"
IMAGE_PATH = r"data/MoNuSeg/test/images/monuseg_test_0000.png"
MASK_PATH = r"data/MoNuSeg/test/masks/monuseg_test_0000.png"
RESULT_DIR = r"single_image_result"
THRESHOLD = 0.5
DEVICE = "cuda"


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def imwrite(path: Path, image: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"Görüntü yazılamadı: {path}")
    buffer.tofile(str(path))


def pad_to_multiple(image: np.ndarray, multiple: int = 32):
    h, w = image.shape[:2]
    out_h = int(np.ceil(h / multiple) * multiple)
    out_w = int(np.ceil(w / multiple) * multiple)
    pad_h = out_h - h
    pad_w = out_w - w
    if pad_h == 0 and pad_w == 0:
        return image, h, w
    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return padded, h, w


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image).float().unsqueeze(0)


@torch.no_grad()
def predict(model, image_rgb: np.ndarray, device):
    padded, h, w = pad_to_multiple(image_rgb)
    tensor = image_to_tensor(padded).to(device)
    logits = model(tensor)
    prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    return prob[:h, :w]


def make_overlay(image_rgb, mask, pred):
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    overlay = image_bgr.copy()
    pred_bool = pred.astype(bool)
    mask_bool = mask.astype(bool)
    overlay[pred_bool] = (0.55 * overlay[pred_bool] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
    overlay[mask_bool] = (0.70 * overlay[mask_bool] + 0.30 * np.array([0, 255, 0])).astype(np.uint8)
    return overlay


def main():
    device = torch.device(DEVICE if DEVICE == "cpu" or torch.cuda.is_available() else "cpu")
    out_dir = Path(RESULT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = _load_rgb(IMAGE_PATH)
    mask = _load_mask(MASK_PATH).astype(np.float32)

    model = get_model(MODEL_NAME, encoder_name=ENCODER, encoder_weights=None, in_channels=3, classes=1).to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    prob = predict(model, image, device)
    pred = (prob > THRESHOLD).astype(np.uint8)
    metrics = compute_all_metrics(prob, mask, threshold=THRESHOLD, fast=False)

    imwrite(out_dir / "prediction_mask.png", pred * 255)
    imwrite(out_dir / "overlay.png", make_overlay(image, mask, pred))
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2, ensure_ascii=False)

    print("Sonuc klasoru:", out_dir)
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
