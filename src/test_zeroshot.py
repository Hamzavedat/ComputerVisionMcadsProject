"""Zero-shot TNBC evaluation for trained resize and patch checkpoints.

Each source checkpoint is evaluated on TNBC test images without fine-tuning.
Resize checkpoints use their source resize protocol and restore the probability
map to the original TNBC image size. Patch checkpoints use tiled patch inference
and average overlapping probabilities.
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
    _grid_positions,
    _list_files,
    _load_mask,
    _load_rgb,
    _match_by_name,
    _pad_to_patch,
    _resize_keep_aspect_no_padding,
    _resolve_dataset_paths,
)
from evaluate import image_to_tensor
from metrics import MetricTracker, compute_all_metrics
from models import get_model


SOURCE_DATASETS = ["monuseg", "dsb2018", "em"]
MODELS = ["unet", "unetpp", "deeplabv3p"]
TRAIN_PROTOCOLS = {
    "resize": "results_final_resize",
    "patch": "results_final_patch",
}
TARGET_DATASET = "tnbc"
OUTPUT_DIRNAME = "results_zeroshot_tnbc"
PATCH_SIZE = 256
PATCH_STRIDE = 128
PATCH_BATCH_SIZE = 16
THRESHOLD = 0.5
DEVICE = "cuda"


@torch.no_grad()
def predict_resize_protocol(model, image_rgb: np.ndarray, device, source_dataset: str):
    """Predict with the resize protocol used to train the source checkpoint."""
    orig_h, orig_w = image_rgb.shape[:2]
    dummy_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    if source_dataset == "em":
        resized, _ = _resize_keep_aspect_no_padding(image_rgb, dummy_mask, PATCH_SIZE)
    else:
        resized = cv2.resize(
            image_rgb,
            (PATCH_SIZE, PATCH_SIZE),
            interpolation=cv2.INTER_AREA,
        )

    tensor = image_to_tensor(resized).to(device)
    logits = model(tensor)
    prob_small = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
    return cv2.resize(prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)


@torch.no_grad()
def predict_patch_tiled(model, image_rgb: np.ndarray, device):
    """Predict a full image by sliding 256x256 patches and averaging overlaps."""
    orig_h, orig_w = image_rgb.shape[:2]
    padded = _pad_to_patch(image_rgb, PATCH_SIZE, value=0)
    padded_h, padded_w = padded.shape[:2]
    y_positions = _grid_positions(padded_h, PATCH_SIZE, PATCH_STRIDE)
    x_positions = _grid_positions(padded_w, PATCH_SIZE, PATCH_STRIDE)

    prob_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
    count = np.zeros((padded_h, padded_w), dtype=np.float32)
    batch = []
    coords = []

    def flush_batch():
        if not batch:
            return
        tensors = torch.cat([image_to_tensor(patch) for patch in batch], dim=0).to(device)
        logits = model(tensors)
        probs = torch.sigmoid(logits)[:, 0].detach().cpu().numpy().astype(np.float32)
        for prob, (y, x) in zip(probs, coords):
            prob_sum[y : y + PATCH_SIZE, x : x + PATCH_SIZE] += prob
            count[y : y + PATCH_SIZE, x : x + PATCH_SIZE] += 1.0
        batch.clear()
        coords.clear()

    for y in y_positions:
        for x in x_positions:
            batch.append(padded[y : y + PATCH_SIZE, x : x + PATCH_SIZE])
            coords.append((y, x))
            if len(batch) >= PATCH_BATCH_SIZE:
                flush_batch()
    flush_batch()

    prob = prob_sum / np.maximum(count, 1.0)
    return prob[:orig_h, :orig_w]


def evaluate_checkpoint(
    checkpoint_path: Path,
    train_protocol: str,
    source_dataset: str,
    model_name: str,
    target_images,
    target_masks,
    out_dir: Path,
    device,
):
    model = get_model(
        model_name,
        encoder_name=cfg.ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    tracker = MetricTracker()
    per_image_rows = []
    if train_protocol == "patch":
        protocol = "patch_tiling_256_stride_128_overlap_average"
    else:
        protocol = (
            "resize_keep_aspect_no_padding_restore_original"
            if source_dataset == "em"
            else "resize_square_256_restore_original"
        )

    print("\n" + "=" * 88)
    print(
        f"TNBC zero-shot | train={train_protocol} | source={source_dataset.upper()} | "
        f"model={model_name.upper()} | {protocol}"
    )
    print("=" * 88)

    for idx, (image_path, mask_path) in enumerate(zip(target_images, target_masks), start=1):
        name = Path(image_path).stem
        image = _load_rgb(image_path)
        mask = _load_mask(mask_path).astype(np.float32)
        if train_protocol == "patch":
            prob = predict_patch_tiled(model, image, device)
        else:
            prob = predict_resize_protocol(model, image, device, source_dataset)

        metrics = compute_all_metrics(prob, mask, threshold=THRESHOLD, fast=False)
        tracker.update(prob, mask, threshold=THRESHOLD, fast=False)
        per_image_rows.append({"image": name, **{k: float(v) for k, v in metrics.items()}})

        print(
            f"  Test [{idx:03d}/{len(target_images):03d}] {name} | "
            f"IoU={metrics['IoU']:.4f} Dice={metrics['Dice']:.4f} HD95={metrics['HD95']:.2f}"
        )

    avg = tracker.get_averages()
    std = tracker.get_stds()

    run_dir = out_dir / train_protocol / source_dataset / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "source_dataset": source_dataset,
        "target_dataset": TARGET_DATASET,
        "train_protocol": train_protocol,
        "model": model_name,
        "encoder": cfg.ENCODER,
        "checkpoint": str(checkpoint_path),
        "eval_protocol": protocol,
        "threshold": THRESHOLD,
        "metrics": {k: float(v) for k, v in avg.items()},
        "std": {k: float(v) for k, v in std.items()},
    }

    with open(run_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    with open(run_dir / "per_image_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"],
        )
        writer.writeheader()
        writer.writerows(per_image_rows)

    print("\nMetrik         Ortalama        Std")
    print("-----------------------------------")
    for key in ["IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"]:
        print(f"{key:<12} {avg[key]:>10.4f} {std[key]:>10.4f}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "train_protocol": train_protocol,
        "source_dataset": source_dataset,
        "target_dataset": TARGET_DATASET,
        "model": model_name,
        **{k: float(v) for k, v in avg.items()},
    }


def main():
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = cfg.DATA_DIR or str(project_dir / "data")
    out_dir = project_dir / OUTPUT_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(DEVICE if DEVICE == "cpu" or torch.cuda.is_available() else "cpu")
    target_paths = _resolve_dataset_paths(data_dir, TARGET_DATASET)
    target_images, target_masks = _match_by_name(
        _list_files(target_paths["test_img"]),
        _list_files(target_paths["test_mask"]),
    )
    if not target_images:
        raise ValueError("TNBC test görüntüsü bulunamadı.")

    print(f"Target: {TARGET_DATASET.upper()} | {len(target_images)} test image")
    print(f"Output: {out_dir}")

    summary_rows = []
    for train_protocol, results_dirname in TRAIN_PROTOCOLS.items():
        results_dir = project_dir / results_dirname
        print(f"Checkpoints ({train_protocol}): {results_dir}")
        for source_dataset in SOURCE_DATASETS:
            for model_name in MODELS:
                checkpoint_path = results_dir / source_dataset / model_name / "best_model.pth"
                if not checkpoint_path.exists():
                    print(f"Atlandı, checkpoint yok: {checkpoint_path}")
                    continue
                row = evaluate_checkpoint(
                    checkpoint_path,
                    train_protocol,
                    source_dataset,
                    model_name,
                    target_images,
                    target_masks,
                    out_dir,
                    device,
                )
                summary_rows.append(row)

    summary_path = out_dir / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "train_protocol",
                "source_dataset",
                "target_dataset",
                "model",
                "IoU",
                "Dice",
                "Precision",
                "Recall",
                "FOR",
                "HD95",
                "ASD",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n" + "=" * 116)
    print("TNBC ZERO-SHOT OZET")
    print("=" * 116)
    print(
        f"{'Protocol':<10} {'Source':<12} {'Model':<14} {'IoU':>8} {'Dice':>8} "
        f"{'Prec':>8} {'Rec':>8} {'FOR':>8} {'HD95':>8} {'ASD':>8}"
    )
    print("-" * 116)
    for row in summary_rows:
        print(
            f"{row['train_protocol']:<10} {row['source_dataset']:<12} {row['model']:<14} "
            f"{row['IoU']:>8.4f} {row['Dice']:>8.4f} "
            f"{row['Precision']:>8.4f} {row['Recall']:>8.4f} "
            f"{row['FOR']:>8.4f} {row['HD95']:>8.2f} {row['ASD']:>8.2f}"
        )
    print("=" * 116)
    print(f"Özet kaydedildi: {summary_path}")


if __name__ == "__main__":
    main()
