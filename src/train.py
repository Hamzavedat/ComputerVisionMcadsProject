"""Ana eğitim scripti.

Bu proje için tek eğitim giriş noktası burasıdır. Ayarlar
``train_config.py`` dosyasından okunur. Model eğitimi patch veya resize
protokolüyle yapılabilir; final değerlendirme ise her zaman orijinal test
görüntüsünü doğrudan modele vererek hesaplanır.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

import train_config as cfg
from dataset import get_dataloaders
from evaluate import evaluate
from metrics import MetricTracker
from models import DiceBCELoss, get_model


class Trainer:
    def __init__(self, model, model_name, dataset_name, train_loader, val_loader, args, device):
        self.model = model.to(device)
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.args = args
        self.device = device

        self.criterion = DiceBCELoss(dice_weight=0.5, bce_weight=0.5)
        self.optimizer = optim.AdamW(model.parameters(), lr=args["lr"], weight_decay=args["weight_decay"])
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=args["epochs"], eta_min=1e-6
        )
        self.scaler = GradScaler("cuda") if args["amp"] and device.type == "cuda" else None

        self.best_dice = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.train_losses = []
        self.val_history = []

        self.save_dir = Path(args["save_dir"]) / dataset_name / model_name
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0

        for images, masks in self.train_loader:
            images = images.to(self.device)
            masks = masks.to(self.device)
            self.optimizer.zero_grad()

            if self.scaler:
                with autocast("cuda"):
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()

            total_loss += float(loss.item())

        self.scheduler.step()
        avg_loss = total_loss / max(len(self.train_loader), 1)
        self.train_losses.append(avg_loss)
        return avg_loss

    @torch.no_grad()
    def quick_validate(self):
        """Eğitim sırasında hızlı seçim için loader bazlı Dice/IoU."""
        self.model.eval()
        tracker = MetricTracker()

        for images, masks in self.val_loader:
            images = images.to(self.device)
            if self.scaler:
                with autocast("cuda"):
                    outputs = self.model(images)
            else:
                outputs = self.model(images)

            preds = torch.sigmoid(outputs).cpu().numpy()
            targets = masks.numpy()
            for i in range(preds.shape[0]):
                tracker.update(preds[i], targets[i], fast=True)

        return tracker.get_averages()

    def save_checkpoint(self, epoch, metrics):
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metrics": metrics,
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
            "config": self.args,
        }
        torch.save(checkpoint, self.save_dir / "best_model.pth")

    def train(self):
        print("\n" + "=" * 70)
        print(f"{self.dataset_name.upper()} | {self.model_name.upper()} eğitimi başlıyor")
        print(
            f"Epochs: {self.args['epochs']} | Batch: {self.args['batch_size']} | "
            f"LR: {self.args['lr']} | Encoder: {self.args['encoder']}"
        )
        print(f"Train protocol: {'patch' if self.args['patch_train'] else 'resize'}")
        print("=" * 70)

        start = time.time()
        for epoch in range(1, self.args["epochs"] + 1):
            loss = self.train_epoch()
            should_eval = (
                epoch <= self.args["eval_first_epochs"]
                or epoch % self.args["eval_every"] == 0
                or epoch == self.args["epochs"]
            )
            if not should_eval:
                continue

            metrics = self.quick_validate()
            self.val_history.append({"epoch": epoch, **metrics})
            dice = float(metrics["Dice"])

            is_best = dice > self.best_dice
            if is_best:
                self.best_dice = dice
                self.best_epoch = epoch
                self.patience_counter = 0
                self.save_checkpoint(epoch, metrics)
            else:
                self.patience_counter += self.args["eval_every"]

            elapsed = int(time.time() - start)
            best_mark = "* BEST" if is_best else ""
            print(
                f"Epoch [{epoch:3d}/{self.args['epochs']}] | Loss: {loss:.4f} | "
                f"Val Dice: {dice:.4f} | Val IoU: {metrics['IoU']:.4f} | "
                f"{best_mark} | [{elapsed}s]"
            )

            if self.patience_counter >= self.args["patience"]:
                print(f"Early stopping. Best epoch: {self.best_epoch}")
                break

        self.plot_training_curves()

    def final_evaluate(self):
        best_path = self.save_dir / "best_model.pth"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])

        print(f"\n{self.dataset_name.upper()} | {self.model_name.upper()} final testi")
        avg_metrics, std_metrics, per_image = evaluate(
            self.model,
            self.dataset_name,
            self.args["data_dir"],
            self.device,
            threshold=self.args["threshold"],
        )

        print("\nMetrik         Ortalama        Std")
        print("-----------------------------------")
        for key in ["IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"]:
            print(f"{key:<12} {avg_metrics[key]:>10.4f} {std_metrics[key]:>10.4f}")

        results = {
            "model": self.model_name,
            "dataset": self.dataset_name,
            "encoder": self.args["encoder"],
            "best_epoch": self.best_epoch,
            "train_protocol": "patch" if self.args["patch_train"] else "resize",
            "eval_protocol": "direct_full_image_no_patch",
            "metrics": {k: float(v) for k, v in avg_metrics.items()},
            "std": {k: float(v) for k, v in std_metrics.items()},
            "training_params": {
                "epochs": self.args["epochs"],
                "batch_size": self.args["batch_size"],
                "lr": self.args["lr"],
                "patch_size": self.args["patch_size"],
                "patch_stride": self.args["patch_stride"],
                "min_foreground_ratio": self.args["min_foreground_ratio"],
            },
        }

        with open(self.save_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        with open(self.save_dir / "per_image_metrics.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["image", "IoU", "Dice", "Precision", "Recall", "FOR", "HD95", "ASD"],
            )
            writer.writeheader()
            writer.writerows(per_image)

        return avg_metrics

    def plot_training_curves(self):
        if not self.train_losses:
            return
        plt.figure(figsize=(8, 4))
        plt.plot(self.train_losses, label="Train Loss")
        if self.val_history:
            epochs = [row["epoch"] for row in self.val_history]
            dice = [row["Dice"] for row in self.val_history]
            plt.plot(epochs, dice, label="Val Dice")
        plt.xlabel("Epoch")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(self.save_dir / "training_curves.png", dpi=150)
        plt.close()


def build_args():
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = cfg.DATA_DIR or str(project_dir / "data")
    train_protocol = "patch" if cfg.PATCH_TRAIN else "resize"
    save_dir = cfg.SAVE_DIR
    if getattr(cfg, "AUTO_PROTOCOL_SAVE_DIR", True):
        save_dir = f"{cfg.SAVE_DIR}_{train_protocol}"
    save_dir = str(project_dir / save_dir)
    return {
        "model_list": cfg.MODEL_LIST,
        "dataset_list": cfg.DATASET_LIST if cfg.DATASET == "all" else [cfg.DATASET],
        "encoder": cfg.ENCODER,
        "data_dir": data_dir,
        "save_dir": save_dir,
        "epochs": cfg.EPOCHS,
        "batch_size": cfg.BATCH_SIZE,
        "lr": cfg.LR,
        "weight_decay": cfg.WEIGHT_DECAY,
        "patience": cfg.PATIENCE,
        "eval_every": cfg.EVAL_EVERY,
        "eval_first_epochs": cfg.EVAL_FIRST_EPOCHS,
        "patch_size": cfg.PATCH_SIZE,
        "patch_stride": cfg.PATCH_STRIDE,
        "min_foreground_ratio": cfg.MIN_FOREGROUND_RATIO,
        "val_split": cfg.VAL_SPLIT,
        "val_seed": cfg.VAL_SEED,
        "patch_train": cfg.PATCH_TRAIN,
        "device": cfg.DEVICE,
        "num_workers": cfg.NUM_WORKERS,
        "amp": cfg.AMP,
        "cache_data": cfg.CACHE_DATA,
        "persistent_workers": cfg.PERSISTENT_WORKERS,
        "prefetch_factor": cfg.PREFETCH_FACTOR,
        "threshold": cfg.THRESHOLD,
    }


def generate_comparison_table(results_by_model, save_dir, dataset_name):
    rows = []
    print("\n" + "=" * 92)
    print(f"KARŞILAŞTIRMA - {dataset_name.upper()} | final test")
    print("=" * 92)
    print(f"{'Model':<14} {'IoU':>8} {'Dice':>8} {'Prec':>8} {'Rec':>8} {'FOR':>8} {'HD95':>8} {'ASD':>8}")
    print("-" * 92)
    for model_name, metrics in results_by_model.items():
        print(
            f"{model_name:<14} {metrics['IoU']:>8.4f} {metrics['Dice']:>8.4f} "
            f"{metrics['Precision']:>8.4f} {metrics['Recall']:>8.4f} "
            f"{metrics['FOR']:>8.4f} {metrics['HD95']:>8.2f} {metrics['ASD']:>8.2f}"
        )
        rows.append({"model": model_name, **{k: float(v) for k, v in metrics.items()}})
    print("=" * 92)

    out_path = Path(save_dir) / dataset_name / "comparison_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)


def train_one_model(model_name, dataset_name, args, device, train_loader, val_loader):
    model = get_model(
        model_name,
        encoder_name=args["encoder"],
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    )
    trainer = Trainer(model, model_name, dataset_name, train_loader, val_loader, args, device)
    trainer.train()
    results = trainer.final_evaluate()
    del model, trainer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results


def run_dataset(dataset_name, args, device):
    print("\n" + "=" * 70)
    print(f"VERİ SETİ: {dataset_name.upper()}")
    print("=" * 70)

    train_loader, val_loader = get_dataloaders(
        args["data_dir"],
        dataset_name,
        batch_size=args["batch_size"],
        patch_size=args["patch_size"],
        patch_stride=args["patch_stride"],
        num_workers=args["num_workers"],
        patch_train=args["patch_train"],
        min_foreground_ratio=args["min_foreground_ratio"],
        cache_data=args["cache_data"],
        persistent_workers=args["persistent_workers"],
        prefetch_factor=args["prefetch_factor"],
        val_split=args["val_split"],
        val_seed=args["val_seed"],
    )

    all_results = {}
    for model_name in args["model_list"]:
        all_results[model_name] = train_one_model(
            model_name, dataset_name, args, device, train_loader, val_loader
        )

    generate_comparison_table(all_results, args["save_dir"], dataset_name)


def main():
    args = build_args()
    if args["device"] == "cuda" and not torch.cuda.is_available():
        args["device"] = "cpu"
    device = torch.device(args["device"])

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {props.total_memory / 1024**3:.1f} GB")

    print(f"Encoder sabit: {args['encoder']}")
    print(f"Modeller: {', '.join(args['model_list'])}")
    print(f"Datasetler: {', '.join(args['dataset_list'])}")
    print(f"Kayıt klasörü: {args['save_dir']}")

    for dataset_name in args["dataset_list"]:
        run_dataset(dataset_name, args, device)

    print("\nTüm eğitim ve final test tamamlandı.")


if __name__ == "__main__":
    main()
