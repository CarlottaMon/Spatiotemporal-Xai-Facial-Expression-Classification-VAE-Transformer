"""
Data handling for person-wise stratified k-fold evaluation
"""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.utils.frame_indexing import (
    frame_index_from_path,
    label_from_filename,
    select_even_frames_per_video,
    subject_id_from_path,
    video_id_from_path,
)

from src.hybrid.cross_validation.kfold_utils import (
    is_part_unfrozen,
    project_path,
)

LABEL_TO_ID = {"pain": 0, "ekel": 1}
ID_TO_LABEL = {0: "pain", 1: "disgust"}


@dataclass(frozen=True)
class VideoSample:
    video_id: str
    subject_id: str
    y: int
    label: str
    frame_paths: tuple[str, ...] | None = None
    sequence_path: str | None = None


def collect_samples(cfg: SimpleNamespace) -> list[VideoSample]:
    if is_part_unfrozen(cfg):
        return collect_frame_samples(cfg)
    return collect_precomputed_sequence_samples(cfg)


def collect_frame_samples(cfg: SimpleNamespace) -> list[VideoSample]:
    """
    Collect all pain/ekel frame videos below cfg.data.frames_root.

    Existing train/val/test folders are only used as storage locations here.
    The k-fold split is rebuilt person-wise from all collected samples.
    """
    frames_root = project_path(cfg.data.frames_root)
    frame_files = sorted(glob(os.path.join(frames_root, "**", "*.jpg"), recursive=True))
    if not frame_files:
        raise RuntimeError(f"No .jpg frames found below cfg.data.frames_root: {frames_root}")

    labeled_files = [p for p in frame_files if label_from_filename(p) in LABEL_TO_ID]
    if not labeled_files:
        raise RuntimeError(f"No pain/ekel frames found below cfg.data.frames_root: {frames_root}")

    selected_files = select_even_frames_per_video(
        files=labeled_files,
        frames_per_video=cfg.data.frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
    )
    if not selected_files:
        raise RuntimeError("Frame selection returned no files. Check frames_per_video, fps, t_start, and t_end.")

    by_video: dict[str, list[str]] = defaultdict(list)
    for path in selected_files:
        by_video[video_id_from_path(path)].append(path)

    samples: list[VideoSample] = []
    for video_id, paths in sorted(by_video.items()):
        paths = sorted(paths, key=frame_index_from_path)
        label = label_from_filename(paths[0])
        samples.append(
            VideoSample(
                video_id=video_id,
                subject_id=subject_id_from_path(paths[0]),
                y=LABEL_TO_ID[label],
                label=label,
                frame_paths=tuple(paths),
            )
        )

    return samples


def collect_precomputed_sequence_samples(cfg: SimpleNamespace) -> list[VideoSample]:
    """
    Collect frozen/precomputed sequence files

    Expected project format:
        cfg.data.mu_root/train/*.pt
        cfg.data.mu_root/val/*.pt
        cfg.data.mu_root/test/*.pt

    The .pt files are not recomputed here. They are loaded directly during training
    """
    mu_root = project_path(cfg.data.mu_root)
    sequence_files: list[str] = []
    for split in ("train", "val", "test"):
        split_dir = os.path.join(mu_root, split)
        sequence_files.extend(sorted(glob(os.path.join(split_dir, "*.pt"))))

    if not sequence_files:
        raise RuntimeError(f"No .pt files found in cfg.data.mu_root/train,val,test: {mu_root}")

    samples: list[VideoSample] = []
    for path in sequence_files:
        obj = torch.load(path, map_location="cpu")
        y = int(obj["y"])
        if y not in (0, 1):
            continue

        video_id = str(obj.get("video_id", Path(path).stem))
        samples.append(
            VideoSample(
                video_id=video_id,
                subject_id=video_id.split("_")[0],
                y=y,
                label="pain" if y == 0 else "ekel",
                sequence_path=path,
            )
        )

    return samples


class FrameSequenceFoldDataset(Dataset):
    def __init__(self, samples: list[VideoSample], transform):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        if sample.frame_paths is None:
            raise RuntimeError(f"Sample {sample.video_id} has no frame_paths.")

        frames = []
        for path in sample.frame_paths:
            with Image.open(path) as img:
                frames.append(self.transform(img.convert("RGB")))

        return torch.stack(frames, dim=0), sample.y, sample.video_id


class PrecomputedSequenceFoldDataset(Dataset):
    def __init__(self, samples: list[VideoSample], feature_type: str):
        self.samples = samples
        self.feature_type = feature_type
        if self.feature_type not in {"mu", "fc"}:
            raise ValueError(f"Unsupported feature_type={feature_type!r}. Expected 'mu' or 'fc'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        if sample.sequence_path is None:
            raise RuntimeError(f"Sample {sample.video_id} has no sequence_path.")

        obj = torch.load(sample.sequence_path, map_location="cpu")
        if self.feature_type not in obj:
            raise KeyError(
                f"feature_type={self.feature_type!r} requested, but key is missing in {sample.sequence_path}. "
                f"Available keys: {list(obj.keys())}"
            )

        return obj[self.feature_type].float(), sample.y, sample.video_id


def collate_pad_with_video_ids(batch):
    """Pad variable-length sequences and keep video ids for error analysis/XAI."""
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]
    video_ids = [item[2] for item in batch]

    batch_size = len(xs)
    max_len = max(x.shape[0] for x in xs)
    tail_shape = tuple(xs[0].shape[1:])

    x_out = torch.zeros((batch_size, max_len, *tail_shape), dtype=torch.float32)
    mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    y_out = torch.tensor(ys, dtype=torch.long)

    for i, x in enumerate(xs):
        seq_len = x.shape[0]
        x_out[i, :seq_len] = x
        mask[i, :seq_len] = True

    return x_out, y_out, mask, video_ids


def make_fold_loaders(
    cfg: SimpleNamespace,
    train_samples: list[VideoSample],
    val_samples: list[VideoSample],
    test_samples: list[VideoSample],
):
    if is_part_unfrozen(cfg):
        transform = make_frame_transform(cfg.data.img_size)
        
        train_ds = FrameSequenceFoldDataset(train_samples, transform)
        val_ds = FrameSequenceFoldDataset(val_samples, transform)
        test_ds = FrameSequenceFoldDataset(test_samples, transform)
    else:
        train_ds = PrecomputedSequenceFoldDataset(train_samples, cfg.model.feature_type)
        val_ds = PrecomputedSequenceFoldDataset(val_samples, cfg.model.feature_type)
        test_ds = PrecomputedSequenceFoldDataset(test_samples, cfg.model.feature_type)

    loader_kwargs = dict(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        collate_fn=collate_pad_with_video_ids,
    )


    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def make_outer_folds(samples: list[VideoSample], n_splits: int, seed: int):
    y = np.array([s.y for s in samples])
    groups = np.array([s.subject_id for s in samples])
    indices = np.arange(len(samples))

    n_subjects = len(set(groups.tolist()))
    if n_splits > n_subjects:
        raise ValueError(f"n_splits={n_splits} is larger than number of subjects={n_subjects}.")

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(indices, y, groups))


def split_train_val_personwise(
    train_val_samples: list[VideoSample],
    seed: int,
    val_splits: int = 10,
) -> tuple[list[VideoSample], list[VideoSample]]:
    y = np.array([s.y for s in train_val_samples])
    groups = np.array([s.subject_id for s in train_val_samples])
    indices = np.arange(len(train_val_samples))

    n_splits = min(val_splits, len(set(groups.tolist())))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(indices, y, groups))

    train_samples = [train_val_samples[i] for i in train_idx]
    val_samples = [train_val_samples[i] for i in val_idx]
    return train_samples, val_samples


def describe_samples(samples: Iterable[VideoSample]) -> dict:
    samples = list(samples)
    return {
        "n_videos": len(samples),
        "n_subjects": len({s.subject_id for s in samples}),
        "labels": dict(Counter(s.label for s in samples)),
        "subjects": sorted({s.subject_id for s in samples}),
    }

def make_frame_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def flatten_frame_paths(samples: list[VideoSample]) -> list[str]:
    frame_paths: list[str] = []

    for sample in samples:
        if sample.frame_paths is None:
            continue
        frame_paths.extend(sample.frame_paths)

    if not frame_paths:
        raise RuntimeError("No frame paths found in samples.")

    return frame_paths