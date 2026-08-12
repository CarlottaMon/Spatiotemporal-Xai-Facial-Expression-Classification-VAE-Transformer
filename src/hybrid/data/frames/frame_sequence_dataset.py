"""
Dataset for partially unfrozen VAE-Transformer training.

The dataset collects pain and disgust frame files, selects up to the configured
number of unique frames per video within the temporal window, and loads the
selected frames as image tensors.

If fewer real frames are available than requested, the sequence remains shorter
and is padded later by the DataLoader.
"""

import os
from collections import defaultdict
from glob import glob

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.utils.frame_indexing import (
    label_from_filename,
    video_id_from_path,
    frame_index_from_path,
    select_even_frames_per_video,
)


class FrameSequenceDataset(Dataset):
    """
    Load one sequence of frames per video for partially unfrozen training.

    Each sample contains:
    - x: frame sequence tensor [T, C, H, W]
    - y: video label, with pain=0 and disgust=1
    """

    def __init__(
        self,
        root_dir: str,
        transform,
        frames_per_video: int,
        fps: int,
        t_start: float,
        t_end: float,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.fps = fps
        self.t_start = t_start
        self.t_end = t_end

        # collect all frame files
        framepattern = os.path.join(root_dir, "**", "*.jpg")
        files_all = sorted(glob(framepattern, recursive=True))

        if len(files_all) == 0:
            raise RuntimeError(f"No frames found in {root_dir}")

        # keep only relevant labels
        files_all = [
            p for p in files_all
            if label_from_filename(p) in ("pain", "ekel")
        ]

        if len(files_all) == 0:
            raise RuntimeError(f"No pain/ekel frames found in {root_dir}")

        # select up to the configured number of unique frames per video in the time window
        selected = select_even_frames_per_video(
            files=files_all,
            frames_per_video=self.frames_per_video,
            fps=self.fps,
            t_start=self.t_start,
            t_end=self.t_end,
        )

        if len(selected) == 0:
            raise RuntimeError(f"No selected frames in {root_dir}")

        # collect frames with same video id in group (list in dict)
        by_video = defaultdict(list)
        for p in selected:
            vid = video_id_from_path(p)
            by_video[vid].append(p)

        # build self.samples = [([frame1.jpg, frame2.jpg, frame3.jpg ...], label)]
        # convert label to int
        self.samples = []
        for vid, paths in by_video.items():
            paths = sorted(paths, key=frame_index_from_path)

            if len(paths) == 0:
                continue

            label_str = label_from_filename(paths[0])

            if label_str == "pain":
                y = 0
            elif label_str == "ekel":
                y = 1
            else:
                continue

            self.samples.append((paths, y))

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid video samples found in {root_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """Load and transform all selected frames of one video."""
        paths, y = self.samples[idx]

        frames = []

        # load every frame path
        for path in paths:
            img_tensor = None

            try:
                with Image.open(path) as img:
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    img_tensor = self.transform(img)    # [C, H, W]
            except Exception:
                img_tensor = None

            # skip if image is not loadable
            if img_tensor is None:
                continue

            frames.append(img_tensor)

        if len(frames) == 0:
            raise RuntimeError(
                f"Could not load any frame for video sample idx={idx}"
            )

        # [T, C, H, W]
        # converts list to tensor
        x = torch.stack(frames, dim=0)

        return x, y