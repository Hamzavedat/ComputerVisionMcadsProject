"""Dataset utilities for medical image segmentation."""

from __future__ import annotations

import os
from glob import glob
from typing import List, Sequence, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import DataLoader, Dataset


DATASET_PATHS = {
    "monuseg": {
        "train_img": ("MoNuSeg", "train", "images"),
        "train_mask": ("MoNuSeg", "train", "masks"),
        "test_img": ("MoNuSeg", "test", "images"),
        "test_mask": ("MoNuSeg", "test", "masks"),
    },
    "dsb2018": {
        "train_img": ("DSB2018", "train", "images"),
        "train_mask": ("DSB2018", "train", "masks"),
        "test_img": ("DSB2018", "test", "images"),
        "test_mask": ("DSB2018", "test", "masks"),
    },
    "em": {
        "train_img": ("EM", "train", "images"),
        "train_mask": ("EM", "train", "masks"),
        "test_img": ("EM", "test", "images"),
        "test_mask": ("EM", "test", "masks"),
    },
    "tnbc": {
        "train_img": ("TNBC", "train", "images"),
        "train_mask": ("TNBC", "train", "masks"),
        "test_img": ("TNBC", "test", "images"),
        "test_mask": ("TNBC", "test", "masks"),
    },
}

# Backward-compatible name for older scripts that expect string paths.
dataset_paths = {
    dataset: {key: os.path.join("data", *parts) for key, parts in paths.items()}
    for dataset, paths in DATASET_PATHS.items()
}


def _list_files(directory: str) -> List[str]:
    exts = ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"]
    files: List[str] = []
    for ext in exts:
        files.extend(sorted(glob(os.path.join(directory, ext))))
    return files


def _match_by_name(images: Sequence[str], masks: Sequence[str]) -> Tuple[List[str], List[str]]:
    img_dict = {os.path.splitext(os.path.basename(path))[0]: path for path in images}
    mask_dict = {os.path.splitext(os.path.basename(path))[0]: path for path in masks}
    common = sorted(set(img_dict) & set(mask_dict))
    if common:
        return [img_dict[name] for name in common], [mask_dict[name] for name in common]

    n = min(len(images), len(masks))
    return list(images[:n]), list(masks[:n])


def _split_train_val(
    images: Sequence[str],
    masks: Sequence[str],
    val_split: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    if len(images) != len(masks):
        raise ValueError("Görüntü ve maske sayısı eşleşmiyor.")
    if len(images) < 2:
        raise ValueError("Train/validation ayırmak için en az iki görüntü gerekli.")

    indices = np.arange(len(images))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(indices) * val_split)))
    val_count = min(val_count, len(indices) - 1)
    val_indices = set(indices[:val_count].tolist())

    train_images, train_masks, val_images, val_masks = [], [], [], []
    for idx, (image, mask) in enumerate(zip(images, masks)):
        if idx in val_indices:
            val_images.append(image)
            val_masks.append(mask)
        else:
            train_images.append(image)
            train_masks.append(mask)

    return train_images, train_masks, val_images, val_masks


def _load_rgb(path: str) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü okunamadı: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _load_mask(path: str) -> np.ndarray:
    mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Maske okunamadı: {path}")
    if mask.max() > 1:
        mask = (mask > 127).astype(np.uint8)
    return mask


def _pad_to_patch(image: np.ndarray, patch_size: int, value: int = 0) -> np.ndarray:
    h, w = image.shape[:2]
    pad_h = max(patch_size - h, 0)
    pad_w = max(patch_size - w, 0)
    if pad_h == 0 and pad_w == 0:
        return image
    border_value = (value, value, value) if image.ndim == 3 else value
    return cv2.copyMakeBorder(
        image,
        top=0,
        bottom=pad_h,
        left=0,
        right=pad_w,
        borderType=cv2.BORDER_CONSTANT,
        value=border_value,
    )


def _resize_with_aspect_padding(image: np.ndarray, mask: np.ndarray, target_size: int):
    """Resize image/mask without changing aspect ratio, then pad to square."""
    h, w = image.shape[:2]
    scale = min(target_size / max(w, 1), target_size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    image_interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=image_interp)
    resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top

    padded_image = cv2.copyMakeBorder(
        resized_image,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    padded_mask = cv2.copyMakeBorder(
        resized_mask,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    meta = {
        "top": pad_top,
        "left": pad_left,
        "height": new_h,
        "width": new_w,
        "orig_height": h,
        "orig_width": w,
    }
    return padded_image, padded_mask, meta


def _resize_keep_aspect_no_padding(image: np.ndarray, mask: np.ndarray, target_size: int):
    """Resize long edge to target_size without padding or aspect-ratio distortion."""
    h, w = image.shape[:2]
    scale = target_size / max(h, w, 1)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    image_interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=image_interp)
    resized_mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return resized_image, resized_mask


def _grid_positions(length: int, patch_size: int, stride: int) -> List[int]:
    if length <= patch_size:
        return [0]

    positions = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if positions[-1] != last:
        positions.append(last)
    return positions


def get_train_transforms(allow_rotate: bool = True) -> A.Compose:
    """Augmentation for already-cropped patches."""
    transforms = [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
    ]
    if allow_rotate:
        transforms.append(A.RandomRotate90(p=0.5))
    affine_kwargs = {
        "translate_percent": (-0.08, 0.08),
        "scale": (0.9, 1.1),
        "p": 0.5,
    }
    if allow_rotate:
        affine_kwargs["rotate"] = (-30, 30)
    transforms.extend(
        [
            A.Affine(**affine_kwargs),
            A.OneOf(
                [
                    A.GaussNoise(p=0.5),
                    A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                ],
                p=0.25,
            ),
            A.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.15,
                hue=0.05,
                p=0.3,
            ),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms)


def get_val_transforms() -> A.Compose:
    """Validation transform for already-cropped patches."""
    return A.Compose(
        [
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


class MedicalSegmentationDataset(Dataset):
    """Patch-based segmentation dataset."""

    get_train_transforms = staticmethod(lambda patch_size=256: get_train_transforms())
    get_val_transforms = staticmethod(lambda patch_size=256: get_val_transforms())

    def __init__(
        self,
        image_dir: str,
        mask_dir: str,
        image_paths: Sequence[str] | None = None,
        mask_paths: Sequence[str] | None = None,
        transform=None,
        patch_size: int = 256,
        patch_stride: int = 128,
        is_train: bool = True,
        min_foreground_ratio: float = 0.0,
        cache_data: bool = True,
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.patch_size = patch_size
        self.patch_stride = patch_stride
        self.is_train = is_train
        self.min_foreground_ratio = min_foreground_ratio if is_train else 0.0
        self.cache_data = cache_data

        if image_paths is None or mask_paths is None:
            images = _list_files(image_dir)
            masks = _list_files(mask_dir)
            if len(images) != len(masks):
                print(f"  UYARI: {len(images)} görüntü vs {len(masks)} maske")
            self.images, self.masks = _match_by_name(images, masks)
        else:
            self.images = list(image_paths)
            self.masks = list(mask_paths)

        if not self.images:
            raise ValueError(f"Hiç görüntü bulunamadı: {image_dir}")

        self.transform = transform or (get_train_transforms() if is_train else get_val_transforms())
        self._image_cache = None
        self._mask_cache = None
        if self.cache_data:
            print("  Görüntü/maskeler RAM cache'e alınıyor...")
            self._image_cache = [
                _pad_to_patch(_load_rgb(path), self.patch_size, value=0)
                for path in self.images
            ]
            self._mask_cache = [
                _pad_to_patch(_load_mask(path), self.patch_size, value=0)
                for path in self.masks
            ]

        self.samples = self._build_patch_index()
        if not self.samples:
            raise ValueError(f"Hiç patch oluşturulamadı: {image_dir}")

        print(
            f"  Yüklendi: {len(self.images)} görüntü, {len(self.samples)} patch "
            f"(patch={patch_size}, stride={patch_stride})"
        )

    def _build_patch_index(self) -> List[Tuple[int, int, int]]:
        samples: List[Tuple[int, int, int]] = []
        skipped = 0

        for image_idx, mask_path in enumerate(self.masks):
            if self._mask_cache is not None:
                mask = self._mask_cache[image_idx]
            else:
                mask = _pad_to_patch(_load_mask(mask_path), self.patch_size, value=0)
            h, w = mask.shape[:2]

            for y in _grid_positions(h, self.patch_size, self.patch_stride):
                for x in _grid_positions(w, self.patch_size, self.patch_stride):
                    patch_mask = mask[y : y + self.patch_size, x : x + self.patch_size]
                    foreground_ratio = float(patch_mask.mean())
                    if foreground_ratio < self.min_foreground_ratio:
                        skipped += 1
                        continue
                    samples.append((image_idx, y, x))

        if skipped:
            print(f"  Boş/az foreground patch atlandı: {skipped}")
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_idx, y, x = self.samples[idx]
        if self._image_cache is not None and self._mask_cache is not None:
            image = self._image_cache[image_idx]
            mask = self._mask_cache[image_idx]
        else:
            image = _pad_to_patch(_load_rgb(self.images[image_idx]), self.patch_size, value=0)
            mask = _pad_to_patch(_load_mask(self.masks[image_idx]), self.patch_size, value=0)

        image_patch = image[y : y + self.patch_size, x : x + self.patch_size]
        mask_patch = mask[y : y + self.patch_size, x : x + self.patch_size]

        transformed = self.transform(image=image_patch, mask=mask_patch)
        image_tensor = transformed["image"]
        mask_tensor = transformed["mask"].float().unsqueeze(0)
        return image_tensor, mask_tensor


class ResizedMedicalSegmentationDataset(Dataset):
    """Old full-image resize path kept for ablation/comparison."""

    def __init__(
        self,
        image_dir,
        mask_dir,
        image_paths: Sequence[str] | None = None,
        mask_paths: Sequence[str] | None = None,
        transform=None,
        patch_size=256,
        is_train=True,
        dataset_name=None,
    ):
        if image_paths is None or mask_paths is None:
            self.images, self.masks = _match_by_name(_list_files(image_dir), _list_files(mask_dir))
        else:
            self.images = list(image_paths)
            self.masks = list(mask_paths)
        if not self.images:
            raise ValueError(f"Hiç görüntü bulunamadı: {image_dir}")

        self.patch_size = patch_size
        self.dataset_name = dataset_name
        allow_rotate = not (is_train and self.dataset_name == "em")
        self.transform = transform or A.Compose(
            [
                *(get_train_transforms(allow_rotate=allow_rotate).transforms[:-2] if is_train else []),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ]
        )
        mode = "EM keep-aspect/no-pad" if self.dataset_name == "em" else "square resize"
        print(f"  Yüklendi: {len(self.images)} {mode} görüntü")

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = _load_rgb(self.images[idx])
        mask = _load_mask(self.masks[idx])
        if self.dataset_name == "em":
            image, mask = _resize_keep_aspect_no_padding(image, mask, self.patch_size)
        else:
            image = cv2.resize(image, (self.patch_size, self.patch_size), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (self.patch_size, self.patch_size), interpolation=cv2.INTER_NEAREST)
        transformed = self.transform(image=image, mask=mask)
        return transformed["image"], transformed["mask"].float().unsqueeze(0)


def _resolve_dataset_paths(data_dir: str, dataset_name: str):
    if dataset_name not in DATASET_PATHS:
        raise ValueError(f"Bilinmeyen dataset: {dataset_name}. Seçenekler: {list(DATASET_PATHS)}")
    paths = {
        key: os.path.join(data_dir, *parts)
        for key, parts in DATASET_PATHS[dataset_name].items()
    }
    for key, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Dizin bulunamadı ({key}): {path}")
    return paths


def get_dataloaders(
    data_dir,
    dataset_name="monuseg",
    batch_size=8,
    patch_size=256,
    patch_stride=128,
    num_workers=2,
    patch_train=True,
    min_foreground_ratio=0.0,
    cache_data=True,
    persistent_workers=True,
    prefetch_factor=2,
    val_split=0.15,
    val_seed=42,
):
    """Create train/validation dataloaders from the training split only."""
    paths = _resolve_dataset_paths(data_dir, dataset_name)
    print(f"\nDataset: {dataset_name.upper()}")

    all_train_images, all_train_masks = _match_by_name(
        _list_files(paths["train_img"]),
        _list_files(paths["train_mask"]),
    )
    train_images, train_masks, val_images, val_masks = _split_train_val(
        all_train_images,
        all_train_masks,
        val_split=val_split,
        seed=val_seed,
    )
    print(
        f"  Train/val split: {len(train_images)} train görüntü, "
        f"{len(val_images)} val görüntü (test seti final evaluation için ayrıldı)"
    )

    if patch_train:
        train_dataset = MedicalSegmentationDataset(
            paths["train_img"],
            paths["train_mask"],
            image_paths=train_images,
            mask_paths=train_masks,
            patch_size=patch_size,
            patch_stride=patch_stride,
            is_train=True,
            min_foreground_ratio=min_foreground_ratio,
            cache_data=cache_data,
        )
        val_dataset = MedicalSegmentationDataset(
            paths["train_img"],
            paths["train_mask"],
            image_paths=val_images,
            mask_paths=val_masks,
            patch_size=patch_size,
            patch_stride=patch_size,
            is_train=False,
            cache_data=cache_data,
        )
    else:
        train_dataset = ResizedMedicalSegmentationDataset(
            paths["train_img"],
            paths["train_mask"],
            image_paths=train_images,
            mask_paths=train_masks,
            patch_size=patch_size,
            is_train=True,
            dataset_name=dataset_name,
        )
        val_dataset = ResizedMedicalSegmentationDataset(
            paths["train_img"],
            paths["train_mask"],
            image_paths=val_images,
            mask_paths=val_masks,
            patch_size=patch_size,
            is_train=False,
            dataset_name=dataset_name,
        )

    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        loader_kwargs["prefetch_factor"] = prefetch_factor

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        **loader_kwargs,
    )

    print(f"  Train: {len(train_dataset)} örnek, {len(train_loader)} batch")
    print(f"  Val:   {len(val_dataset)} örnek")
    return train_loader, val_loader
