"""
Create data loaders for partially unfrozen VAE-Transformer training.

Frame sequences are padded with zeros to the longest sequence in each batch.
The mask distinguishes existing sequence positions from added padding positions.
Real frames are marked as valid and added zero-padding positions are masked out.
"""

import os

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from src.hybrid.data.frames.frame_sequence_dataset import FrameSequenceDataset


# padding with 0s to reach same sequence length for every video
def collate_pad_frames(batch):
    """
    Pad frame sequences within a batch to a common length.

    batch: list[(x[T,C,H,W], y)]

    returns:
      X: [B, T_max, C, H, W]     T_max = max number of frames
      Y: [B]
      mask: [B, T_max]  (True = existing sequence position, False = padding)
    """
    # batch = [(x1, y1),(x2, y2),(x3, y3)] to xs = [x1, x2, x3] and ys = [y1, y2, y3]
    xs = [item[0] for item in batch]    # sequences/videos from one batch
    ys = [item[1] for item in batch]    # labels from one batch

    B = len(xs)  # size of batch
    C = xs[0].shape[1]  # channels of first frame sequence
    H = xs[0].shape[2]  # height
    W = xs[0].shape[3]  # width

    lengths = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)  # length of every sequence
    T_max = int(lengths.max().item())   # number of frames of longest video in batch

    X = torch.zeros(B, T_max, C, H, W, dtype=torch.float32)   # 0 tensor for data
    mask = torch.zeros(B, T_max, dtype=torch.bool)  # mask, filled with bool 0 = False
    Y = torch.tensor(ys, dtype=torch.long)  # labels tensor, e.g. Y = tensor([0,1,0])

    for i, x in enumerate(xs):      # index, sequence
        t = x.shape[0]              # length of sequence
        X[i, :t] = x                # fill t-positions
        mask[i, :t] = True          # real frame positions are valid; added padding remains False

    return X, Y, mask


# create train, val and test dataset and their dataLoaders
def make_frame_loaders(cfg):
    """Create train, validation, and test data loaders from frame sequences."""

    frame_transform = transforms.Compose([
        transforms.Resize((cfg.data.img_size, cfg.data.img_size)),
        transforms.ToTensor(),  # valuespace [0,1], form [C,H,W]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # -> [-1,1]
    ])

    train_ds = FrameSequenceDataset(
        root_dir=os.path.join(cfg.data.frames_root, "train"),
        transform=frame_transform,
        frames_per_video=cfg.data.frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
    )

    val_ds = FrameSequenceDataset(
        root_dir=os.path.join(cfg.data.frames_root, "val"),
        transform=frame_transform,
        frames_per_video=cfg.data.frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
    )

    test_ds = FrameSequenceDataset(
        root_dir=os.path.join(cfg.data.frames_root, "test"),
        transform=frame_transform,
        frames_per_video=cfg.data.frames_per_video,
        fps=cfg.data.fps,
        t_start=cfg.data.t_start,
        t_end=cfg.data.t_end,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        collate_fn=collate_pad_frames,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        collate_fn=collate_pad_frames,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        collate_fn=collate_pad_frames,
    )

    return train_loader, val_loader, test_loader