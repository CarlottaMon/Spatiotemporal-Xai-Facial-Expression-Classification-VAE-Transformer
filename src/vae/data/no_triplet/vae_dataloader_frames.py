import os
from torch.utils.data import DataLoader
from torchvision import transforms
from collections import defaultdict
from .vae_dataset_frames import FrameDataset

"""Dataloader:
- for batching, shuffling, parallel loading
- uses FrameDataset to define loading frame data to make them available for VAE training.
"""

def vae_dataloader(             # factory function to create 3 dataloaders for VAE training, validation, testing
    frames_faces_root: str = "/data/monath/frames_faces",
    batch_size: int = 64,
    num_workers: int = 4,
    img_size: int = 128,    # default
    limit_frames: bool = True,
    fps: int = 25,
    start_sec: float = 1.5,
    end_sec: float = 8.5,
    stride: int = 10,
):
    # tanh im Decoder => wir wollen Inputs in [-1, 1]
    frame_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),  # valuespace [0,1], form [C,H,W]
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # -> [-1,1] (decoder uses tanh as activation function)
    ])

    train_root = os.path.join(frames_faces_root, "train")
    val_root   = os.path.join(frames_faces_root, "val")
    test_root  = os.path.join(frames_faces_root, "test")

    train_ds = FrameDataset(train_root, transform=frame_transform)
    val_ds   = FrameDataset(val_root, transform=frame_transform)
    test_ds  = FrameDataset(test_root, transform=frame_transform)

    if limit_frames:
        train_ds.frames = _limit_frames_per_video(train_ds.frames, fps, start_sec, end_sec, stride)
        val_ds.frames   = _limit_frames_per_video(val_ds.frames,   fps, start_sec, end_sec, stride)
        test_ds.frames  = _limit_frames_per_video(test_ds.frames,  fps, start_sec, end_sec, stride)

    print(f"[VAE] Train subjects loaded: {_count_subjects(train_ds.frames)} | frames: {len(train_ds.frames)}")
    print(f"[VAE] Val subjects loaded:   {_count_subjects(val_ds.frames)}   | frames: {len(val_ds.frames)}")
    print(f"[VAE] Test subjects loaded:  {_count_subjects(test_ds.frames)}  | frames: {len(test_ds.frames)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,            # order changes every epoch
                              num_workers=num_workers)     
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,           # no shuffling for comparability
                              num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers)

    return train_loader, val_loader, test_loader

def _limit_frames_per_video(frame_paths, fps, start_sec, end_sec, stride):
    start_idx = int(start_sec * fps)
    end_idx   = int(end_sec * fps)

    # group by .../<split>/<SUBJECT>/<VIDEO>/<frame>.jpg
    groups = defaultdict(list)
    for p in frame_paths:
        parts = os.path.normpath(p).split(os.sep)
        key = (parts[-3], parts[-2])  # (subject, video)
        groups[key].append(p)

    limited = []
    for _, paths in groups.items():
        paths.sort()                 # ensure frame_000001, frame_000002, ...
        limited.extend(paths[start_idx:end_idx:stride])

    return sorted(limited)

def _count_subjects(frame_paths):
    subs = set()
    for p in frame_paths:
        parts = os.path.normpath(p).split(os.sep)
        subs.add(parts[-3])  # subject
    return len(subs)

