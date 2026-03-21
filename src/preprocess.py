"""
Preprocessing: discover videos recursively, extract frames, resize, normalize, stratified split.
Saves one .npy per video (shape: FRAMES_PER_VIDEO, H, W, 3) and a manifest CSV.
"""
import os
import csv
import random
import numpy as np
import cv2
from tqdm import tqdm

from .config import (
    REAL_DIR,
    FAKE_DIR,
    PROCESSED_DIR,
    FRAMES_PER_VIDEO,
    IMG_SIZE,
    NORMALIZE_TO_01,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    SEED,
    LABEL_REAL,
    LABEL_FAKE,
)


def find_videos_recursive(root_dir, extensions=(".mp4", ".avi", ".mov")):
    """Find all video files under root_dir (any nesting). Returns list of absolute paths."""
    paths = []
    root_dir = os.path.abspath(root_dir)
    if not os.path.isdir(root_dir):
        return paths
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.lower().endswith(extensions):
                paths.append(os.path.join(dirpath, f))
    return sorted(paths)


def extract_frames(video_path, num_frames, img_size, normalize):
    """
    Extract num_frames evenly spaced frames; resize to (img_size, img_size); optional [0,1].
    Returns array shape (num_frames, img_size, img_size, 3) or None on failure.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return None
    # Indices to sample (evenly spaced)
    indices = np.linspace(0, total - 1, num=num_frames, dtype=int)
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return None
        # BGR -> RGB, resize
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        if normalize:
            frame = frame.astype(np.float32) / 255.0
        else:
            frame = frame.astype(np.uint8)
        frames.append(frame)
    cap.release()
    return np.stack(frames, axis=0)


def stratified_split(items_by_label, train_ratio, val_ratio, test_ratio, seed):
    """items_by_label = {0: [paths], 1: [paths]}. Returns train, val, test lists of (path, label)."""
    random.seed(seed)
    train, val, test = [], [], []
    for label, paths in items_by_label.items():
        shuffled = list(paths)
        random.shuffle(shuffled)
        n = len(shuffled)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val
        for i, p in enumerate(shuffled):
            if i < n_train:
                train.append((p, label))
            elif i < n_train + n_val:
                val.append((p, label))
            else:
                test.append((p, label))
    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test


def run_preprocess():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    for sub in ("train", "val", "test"):
        os.makedirs(os.path.join(PROCESSED_DIR, sub), exist_ok=True)

    # Discover videos recursively
    real_paths = find_videos_recursive(REAL_DIR)
    fake_paths = find_videos_recursive(FAKE_DIR)
    print(f"Found {len(real_paths)} real, {len(fake_paths)} fake videos.")

    if len(real_paths) == 0 or len(fake_paths) == 0:
        raise FileNotFoundError(
            f"No videos under {REAL_DIR} or {FAKE_DIR}. Check paths and nested folders."
        )

    # Use minimum count so we have balanced classes (optional: cap both to 300)
    n_per_class = min(len(real_paths), len(fake_paths))
    real_paths = real_paths[:n_per_class]
    fake_paths = fake_paths[:n_per_class]
    print(f"Using {n_per_class} per class (balanced).")

    items_by_label = {LABEL_REAL: real_paths, LABEL_FAKE: fake_paths}
    train_list, val_list, test_list = stratified_split(
        items_by_label, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED
    )

    manifest_rows = []
    for split_name, pairs in [("train", train_list), ("val", val_list), ("test", test_list)]:
        split_dir = os.path.join(PROCESSED_DIR, split_name)
        for idx, (video_path, label) in enumerate(tqdm(pairs, desc=f"Preprocess {split_name}")):
            video_id = f"{split_name}_{label}_{idx}_{os.path.basename(video_path)}"
            safe_id = "".join(c if c.isalnum() or c in "._-" else "_" for c in video_id)
            npy_path = os.path.join(split_dir, f"{safe_id}.npy")
            frames = extract_frames(
                video_path, FRAMES_PER_VIDEO, IMG_SIZE, NORMALIZE_TO_01
            )
            if frames is None:
                continue
            np.save(npy_path, frames)
            manifest_rows.append({"split": split_name, "path": npy_path, "label": label})

    manifest_path = os.path.join(PROCESSED_DIR, "manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "path", "label"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"Preprocessing done. Manifest: {manifest_path}")
    return manifest_path


if __name__ == "__main__":
    run_preprocess()
