"""
PyTorch Dataset: load (frames, label) from manifest; same augmentation for both classes.
"""
import csv
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from .config import PROCESSED_DIR, LABEL_REAL, LABEL_FAKE


def get_manifest_path():
    return os.path.join(PROCESSED_DIR, "manifest.csv")


def load_manifest(split_filter=None):
    """Load manifest.csv; if split_filter in ('train','val','test'), filter to that split."""
    path = get_manifest_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Run preprocessing first. Missing: {path}")
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if split_filter is None or row["split"] == split_filter:
                rows.append({"path": row["path"], "label": int(row["label"])})
    return rows


class VideoDataset(Dataset):
    """Load one video (npy) per sample; apply same augmentation to all (balanced)."""

    def __init__(self, manifest_rows, augment=False, img_size=224):
        self.rows = manifest_rows
        self.augment = augment
        self.img_size = img_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        path = row["path"]
        label = int(row["label"])
        frames = np.load(path)  # (T, H, W, 3) float [0,1] or uint8
        if frames.dtype == np.uint8:
            frames = frames.astype(np.float32) / 255.0
        # Apply same augmentation to every frame (balanced for real/fake)
        if self.augment:
            frames = self._augment_frames(frames)
        # (T, H, W, C) -> (T, C, H, W) for PyTorch
        frames = torch.from_numpy(frames).float().permute(0, 3, 1, 2)
        return frames, label

    def _augment_frames(self, frames):
        """Apply horizontal flip, rotation, brightness equally to all frames."""
        out = []
        # One random draw per sample (same for all frames)
        hflip = np.random.rand() > 0.5
        rot = np.random.choice([0, 90, 180, 270])
        bright = 0.2 * (np.random.rand() - 0.5)  # small brightness delta
        for i in range(frames.shape[0]):
            x = frames[i]
            if hflip:
                x = np.flip(x, axis=1).copy()
            if rot != 0:
                k = rot // 90
                x = np.rot90(x, k).copy()
            x = np.clip(x + bright, 0.0, 1.0).astype(np.float32)
            out.append(x)
        return np.stack(out, axis=0)


def get_dataloaders(batch_size=8, num_workers=0):
    """Returns train, val, test DataLoaders. Train has augmentation."""
    from torch.utils.data import DataLoader

    train_rows = load_manifest("train")
    val_rows = load_manifest("val")
    test_rows = load_manifest("test")
    train_ds = VideoDataset(train_rows, augment=True)
    val_ds = VideoDataset(val_rows, augment=False)
    test_ds = VideoDataset(test_rows, augment=False)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader
