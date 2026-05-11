"""Resize eğitilmiş modeller için restore test protokolü.

Bu script checkpointleri yeniden eğitmez. ``results_final_resize`` altında
bulunan modelleri okur, test görüntüsünü 256x256 boyutuna indirir, model
tahminini alır, tahmini orijinal görüntü boyutuna geri ölçekler ve metrikleri
orijinal ground truth maske üzerinden hesaplar.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))

import train_config as cfg
from dataset import (
    _list_files,
    _load_mask,
    _load_rgb,
    _match_by_name,
    _resize_keep_aspect_no_padding,
    _resize_with_aspect_padding,
    _resolve_dataset_paths,
)
from metrics import MetricTracker, compute_all_metrics
from models import get_model


RESULTS_DIR = "results_final_resize"
OUTPUT_SUFFIX = "resize_restore"
PATCH_SIZE = 256
THRESHOLD = 0.5
DEVICE = "cuda"
DATASETS = ["monuseg", "dsb2018", "em"]
MODELS = ["unet", "unetpp", "deeplabv3p"]
ENCODER = "resnet18"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _resolve_results_dir(project_dir: Path) -> Path:
    candidates = [project_dir / RESULTS_DIR, project_dir / "src" / RESULTS_DIR]
    for candidate in candidates:
        if not candidate.exists():
            continue
        for dataset_name in DATASETS:
            for model_name in MODELS:
                if (candidate / dataset_name / model_name / "best_model.pth").exists():
                    return candidate
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    image = image_rgb.astype(np.float32) / 255.0
    image = (image - MEAN) / STD
    image = np.transpose(image, (2, 0, 1))
    return torch.from_numpy(image).float().unsqueeze(0)


@torch.no_grad()
def predict_resize_restore(model, image_rgb: np.ndarray, device, dataset_name: str):
    orig_h, orig_w = image_rgb.shape[:2]
    dummy_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    if dataset_name == "em":
        resized, _ = _resize_keep_aspect_no_padding(image_rgb, dummy_mask, PATCH_SIZE)
        tensor = image_to_tensor(resized).to(device)
        logits = model(tensor)
        prob_small = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
        return cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    resized, _, meta = _resize_with_aspect_padding(image_rgb, dummy_mask, PATCH_SIZE)
    tensor = image_to_tensor(resized).to(device)
    logits = model(tensor)
    prob_256 = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    top = meta["top"]
    left = meta["left"]
    height = meta["height"]
    width = meta["width"]
    prob_valid = prob_256[top : top + height, left : left + width]
    prob = cv2.resize(prob_valid, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return prob


def evaluate_checkpoint(results_dir: Path, dataset_name: str, model_name: str, device):
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = cfg.DATA_DIR or str(project_dir / "data")
    checkpoint_path = results_dir / dataset_name / model_name / "best_model.pth"
    if not checkpoint_path.exists():
        print(f"Atlandı, checkpoint yok: {checkpoint_path}")
        return None

    paths = _resolve_dataset_paths(data_dir, dataset_name)
    images, masks = _match_by_name(_list_files(paths["test_img"]), _list_files(paths["test_mask"]))

    model = get_model(model_name, encoder_name=ENCODER, encoder_weights=None, in_channels=3, classes=1).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tracker = MetricTracker()
    per_image_rows = []

    print("\n" + "=" * 80)
    print(f"{dataset_name.upper()} | {model_name.upper()} | resize -> predict -> restore")
    print("=" * 80)

    for idx, (image_path, mask_path) in enumerate(zip(images, masks), start=1):
        name = Path(image_path).stem
        image = _load_rgb(image_path)
        mask = _load_mask(mask_path).astype(np.float32)
        prob = predict_resize_restore(model, image, device, dataset_name)

        metrics = compute_all_metrics(prob, mask, threshold=THRESHOLD, fast=False)
        tracker.update(prob, mask, threshold=THRESHOLD, fast=False)
        per_image_rows.append({"image": name, **{k: float(v) for k, v in metrics.items()}})
        print(
            f"  Test [{idx:03d}/{len(images):03d}] {name} | "
            f"IoU={metrics['IoU']:.4f} Dice={metrics['Dice']:.4f} HD95={metrics['HD95']:.2f}"
        )

    avg = tracker.get_averages()
    std = tracker.get_stds()

    out_dir = results_dir / dataset_name / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": model_name,
        "dataset": dataset_name,
        "encoder": ENCODER,
        "checkpoint": str(checkpoint_path),
        "eval_protocol": (
            "em_keep_aspect_no_pad_else_resize_keep_aspect_padding_restore_original"
        ),
        "threshold": THRESHOLD,
        "metrics": {k: float(v) for k, v in avg.items()},
        "std": {k: float(v) for k, v in std.items()},
    }

    with open(out_dir / f"results_{OUTPUT_SUFFIX}.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    with open(out_dir / f"per_image_metrics_{OUTPUT_SUFFIX}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"])
        writer.writeheader()
        writer.writerows(per_image_rows)

    print("\nMetrik         Ortalama        Std")
    print("-----------------------------------")
    for key in ["IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"]:
        print(f"{key:<12} {avg[key]:>10.4f} {std[key]:>10.4f}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"dataset": dataset_name, "model": model_name, **{k: float(v) for k, v in avg.items()}}


def main():
    device = torch.device(DEVICE if DEVICE == "cpu" or torch.cuda.is_available() else "cpu")
    summary_rows = []
    project_dir = Path(__file__).resolve().parents[1]
    results_dir = _resolve_results_dir(project_dir)

    for dataset_name in DATASETS:
        for model_name in MODELS:
            row = evaluate_checkpoint(results_dir, dataset_name, model_name, device)
            if row is not None:
                summary_rows.append(row)

    out_path = results_dir / f"summary_{OUTPUT_SUFFIX}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "model", "IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nÖzet kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
