"""Segmentation metrics used during validation and final testing."""

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


def _to_numpy(tensor):
    """Convert tensors or arrays to numpy."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.array(tensor)


def _threshold(pred, threshold=0.5):
    """Binarize prediction probabilities."""
    return (pred > threshold).astype(np.float32)


def iou_score(pred, target, threshold=0.5, smooth=1e-6):
    """Intersection over Union (Jaccard Index)."""
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    pred = _threshold(pred, threshold)

    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def dice_score(pred, target, threshold=0.5, smooth=1e-6):
    """Dice coefficient."""
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    pred = _threshold(pred, threshold)

    intersection = (pred * target).sum()
    return (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def precision_score(pred, target, threshold=0.5, smooth=1e-6):
    """Precision = TP / (TP + FP)."""
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    pred = _threshold(pred, threshold)

    tp = (pred * target).sum()
    fp = (pred * (1 - target)).sum()
    return (tp + smooth) / (tp + fp + smooth)


def recall_score(pred, target, threshold=0.5, smooth=1e-6):
    """Recall = TP / (TP + FN)."""
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    pred = _threshold(pred, threshold)

    tp = (pred * target).sum()
    fn = ((1 - pred) * target).sum()
    return (tp + smooth) / (tp + fn + smooth)


def for_score(pred, target, threshold=0.5, smooth=1e-6):
    """False Omission Rate (FOR) = FN / (FN + TN)."""
    pred = _to_numpy(pred)
    target = _to_numpy(target)
    pred = _threshold(pred, threshold)

    fn = ((1 - pred) * target).sum()
    tn = ((1 - pred) * (1 - target)).sum()
    return (fn + smooth) / (fn + tn + smooth)


def _surface_distances(pred, target):
    """Compute surface distances between two binary masks."""
    pred = pred.astype(bool)
    target = target.astype(bool)

    if not pred.any() or not target.any():
        return np.array([0.0]), np.array([0.0])

    from scipy.ndimage import binary_erosion

    pred_border = pred ^ binary_erosion(pred, iterations=1)
    target_border = target ^ binary_erosion(target, iterations=1)

    dt_pred = distance_transform_edt(~pred_border)
    dt_target = distance_transform_edt(~target_border)

    surf_dist_pred_to_target = dt_target[pred_border]
    surf_dist_target_to_pred = dt_pred[target_border]

    if len(surf_dist_pred_to_target) == 0:
        surf_dist_pred_to_target = np.array([0.0])
    if len(surf_dist_target_to_pred) == 0:
        surf_dist_target_to_pred = np.array([0.0])

    return surf_dist_pred_to_target, surf_dist_target_to_pred


def hausdorff_distance_95(pred, target, threshold=0.5):
    """Hausdorff Distance, 95th percentile."""
    pred = _to_numpy(pred).squeeze()
    target = _to_numpy(target).squeeze()
    pred = _threshold(pred, threshold)

    if not pred.any() or not target.any():
        return 0.0

    sd_p2t, sd_t2p = _surface_distances(pred, target)
    all_distances = np.concatenate([sd_p2t, sd_t2p])
    return np.percentile(all_distances, 95)


def average_surface_distance(pred, target, threshold=0.5):
    """Average Surface Distance (ASD)."""
    pred = _to_numpy(pred).squeeze()
    target = _to_numpy(target).squeeze()
    pred = _threshold(pred, threshold)

    if not pred.any() or not target.any():
        return 0.0

    sd_p2t, sd_t2p = _surface_distances(pred, target)
    return (sd_p2t.mean() + sd_t2p.mean()) / 2.0


def compute_all_metrics(pred, target, threshold=0.5, fast=False):
    """Compute all metrics, or only Dice/IoU when fast=True."""
    metrics = {
        "IoU": iou_score(pred, target, threshold),
        "Dice": dice_score(pred, target, threshold),
    }

    if not fast:
        metrics.update(
            {
                "Precision": precision_score(pred, target, threshold),
                "Recall": recall_score(pred, target, threshold),
                "FOR": for_score(pred, target, threshold),
                "HD95": hausdorff_distance_95(pred, target, threshold),
                "ASD": average_surface_distance(pred, target, threshold),
            }
        )

    return metrics


class MetricTracker:
    """Collect metric values and return means/stds."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.metrics = {
            "IoU": [],
            "Dice": [],
            "Precision": [],
            "Recall": [],
            "FOR": [],
            "HD95": [],
            "ASD": [],
        }

    def update(self, pred, target, threshold=0.5, fast=False):
        metrics = compute_all_metrics(pred, target, threshold, fast=fast)
        for key, value in metrics.items():
            if key in self.metrics:
                self.metrics[key].append(value)

    def get_averages(self):
        return {key: np.mean(value) if value else 0.0 for key, value in self.metrics.items()}

    def get_stds(self):
        return {key: np.std(value) if value else 0.0 for key, value in self.metrics.items()}

    def summary(self):
        avgs = self.get_averages()
        stds = self.get_stds()

        print(f"\n{'Metrik':<12} {'Ortalama':>10} {'Std':>10}")
        print("-" * 35)
        for key in self.metrics:
            print(f"{key:<12} {avgs[key]:>10.4f} {stds[key]:>10.4f}")
        print()

        return avgs


if __name__ == "__main__":
    pred = np.random.rand(1, 1, 256, 256)
    target = (np.random.rand(1, 1, 256, 256) > 0.5).astype(float)

    metrics = compute_all_metrics(pred, target)
    print("Test metrikleri:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
