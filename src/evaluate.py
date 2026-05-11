"""Final test metrikleri.

Test görüntüleri eğitim sırasında kullanılmaz. Bu modüldeki ``evaluate``
fonksiyonu eğitim bittikten sonra orijinal test görüntüsünü doğrudan modele
verir ve metrikleri orijinal maske üzerinden hesaplar.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import _list_files, _load_mask, _load_rgb, _match_by_name, _resolve_dataset_paths
from metrics import MetricTracker, compute_all_metrics


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pad_to_multiple(image: np.ndarray, multiple: int = 32):
    h, w = image.shape[:2]
    out_h = int(np.ceil(h / multiple) * multiple)
    out_w = int(np.ceil(w / multiple) * multiple)
    pad_h = out_h - h
    pad_w = out_w - w
    if pad_h == 0 and pad_w == 0:
        return image, h, w
    value = (0, 0, 0) if image.ndim == 3 else 0
    padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=value)
    return padded, h, w


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image).float().unsqueeze(0)


@torch.no_grad()
def predict(model, image_rgb: np.ndarray, device):
    padded, h, w = pad_to_multiple(image_rgb, multiple=32)
    tensor = image_to_tensor(padded).to(device)
    logits = model(tensor)
    prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    return prob[:h, :w]


@torch.no_grad()
def evaluate(model, dataset_name: str, data_dir: str, device, threshold: float = 0.5):
    model.eval()
    paths = _resolve_dataset_paths(data_dir, dataset_name)
    images, masks = _match_by_name(_list_files(paths["test_img"]), _list_files(paths["test_mask"]))

    tracker = MetricTracker()
    per_image_rows = []

    for idx, (image_path, mask_path) in enumerate(zip(images, masks), start=1):
        name = Path(image_path).stem
        image = _load_rgb(image_path)
        mask = _load_mask(mask_path).astype(np.float32)
        prob = predict(model, image, device)

        metrics = compute_all_metrics(prob, mask, threshold=threshold, fast=False)
        tracker.update(prob, mask, threshold=threshold, fast=False)
        per_image_rows.append({"image": name, **{k: float(v) for k, v in metrics.items()}})

        print(
            f"  Test [{idx:03d}/{len(images):03d}] {name} | "
            f"IoU={metrics['IoU']:.4f} Dice={metrics['Dice']:.4f} HD95={metrics['HD95']:.2f}"
        )

    return tracker.get_averages(), tracker.get_stds(), per_image_rows
