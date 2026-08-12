import os
from torch.utils.data import DataLoader
from torchvision import transforms
from collections import defaultdict
try:
    # when imported as package (e.g. `from src.vae import ...`) use relative import
    from .vae_frame_dataset import FrameDataset
    from .vae_triplet_dataset import TripletFrameDataset
except Exception:
    # fallback when running the module as a script from the same directory
    from src.vae.data.vae_frame_dataset import FrameDataset
    from src.vae.data.vae_triplet_dataset import TripletFrameDataset

"""Dataloader:
- for batching, shuffling, parallel loading
- uses FrameDataset to define loading frame data to make them available for VAE training.
"""

def _has_bigram(parts, a, b):
    for i in range(len(parts) - 1):
        if parts[i] == a and parts[i + 1] == b:
            return True
    return False


def label_from_filename(path: str) -> str:
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    parts = stem.split("_")

    if "ekel" in parts and "bild" in parts:
        return "ekel"

    if "no_pain" in parts or _has_bigram(parts, "no", "pain"):
        return "unknown"

    if "druck" in parts and "pain" in parts:
        return "pain"

    return "unknown"


def _limit_frames_per_video(frame_paths, fps, start_sec, end_sec):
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
        limited.extend(paths[start_idx:end_idx])

    return sorted(limited)

def _count_subjects(frame_paths):
    subjects = set()
    
    for path in frame_paths:
        parts = os.path.normpath(path).split(os.sep)
        subject = parts[-3]  # Subject ist 3. von rechts
        subjects.add(subject)
    
    return len(subjects)

def _select_frame_at_second(frame_paths, fps: int, sec: float):
    """
    return per video of subject one frame at given second
    """
    target_idx = int((sec * fps))

    groups = defaultdict(list)
    for p in frame_paths:
        parts = os.path.normpath(p).split(os.sep)
        key = (parts[-3], parts[-2])  # (subject, video)
        groups[key].append(p)

    selected = []
    for _, paths in groups.items():
        paths.sort()
        if not paths:
            continue
        idx = min(target_idx, len(paths) - 1)
        selected.append(paths[idx])

    selected.sort()
    return selected



def _keep_only_pain_ekel(frame_paths):
    return [p for p in frame_paths if label_from_filename(p) in ("pain", "ekel")]



def vae_dataloader(             # factory function to create 3 dataloaders for VAE training, validation, testing
    frames_faces_root: str = "/data/monath/frames_faces",
    batch_size: int = 64,
    num_workers: int = 4,
    img_size: int = 128,
    #limit_frames: bool = False,
    fps: int = 25,
    #start_sec: float = 1.5,
    #end_sec: float = 11,
    mode: str = "frames", 
    triplet_seed: int = 42,
):
    # tanh im Decoder => Inputs in [-1, 1]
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

#    if limit_frames:
#        train_ds.frames = _limit_frames_per_video(train_ds.frames, fps, start_sec, end_sec)
#        val_ds.frames   = _limit_frames_per_video(val_ds.frames,   fps, start_sec, end_sec)
#        test_ds.frames  = _limit_frames_per_video(test_ds.frames,  fps, start_sec, end_sec)

    if mode == "triplets":
        # one frame at 6s per video + keep only pain/ekel + triplets
        train_ds.frames = _select_frame_at_second(train_ds.frames, fps, 6.0)
        val_ds.frames   = _select_frame_at_second(val_ds.frames,   fps, 6.0)
        test_ds.frames  = _select_frame_at_second(test_ds.frames,  fps, 6.0)

        train_ds.frames = _keep_only_pain_ekel(train_ds.frames)
        val_ds.frames   = _keep_only_pain_ekel(val_ds.frames)
        test_ds.frames  = _keep_only_pain_ekel(test_ds.frames)

        train_ds = TripletFrameDataset(train_ds, label_from_filename, seed=triplet_seed, same_person=True)
        val_ds   = TripletFrameDataset(val_ds, label_from_filename, seed=triplet_seed + 1)    # different seeds
        test_ds  = TripletFrameDataset(test_ds, label_from_filename, seed=triplet_seed + 2)

        
        base_train_frames = train_ds.base.frames
        base_val_frames   = val_ds.base.frames
        base_test_frames  = test_ds.base.frames

    elif mode == "frames":        
        base_train_frames = train_ds.frames
        base_val_frames   = val_ds.frames
        base_test_frames  = test_ds.frames

    else:
        raise ValueError(f"Unknown mode: {mode}")

    print(f"[VAE] mode={mode}")
    print(f"[VAE] Train subjects: {_count_subjects(base_train_frames)} | frames: {len(base_train_frames)}")
    print(f"[VAE] Val subjects:   {_count_subjects(base_val_frames)}   | frames: {len(base_val_frames)}")
    print(f"[VAE] Test subjects:  {_count_subjects(base_test_frames)}  | frames: {len(base_test_frames)}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader