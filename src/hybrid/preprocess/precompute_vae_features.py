"""
Precompute feature-sequences for all videos in train/val/test splits.

Creates one .pt file per video with:
{
    "x": [N, D],
    "y": int,
    "video_id": str,
    "feature_type": "mu" or "fc",
}

N = number of frames
D = feature dimension
"""

import os
from glob import glob
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image

import argparse
import yaml

from src.utils.frame_indexing import (
    label_from_filename,
    video_id_from_path,
    select_even_frames_per_video,
)
from src.vae.model.vae_wrapper_encoder import load_frozen_vae_encoder





class FlatFrameDataset(Dataset):
    def __init__(self, files, img_size=128):
        self.files = files
        self.tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fp = self.files[idx]
        with Image.open(fp) as img:
            img = img.convert("RGB")
            x = self.tf(img)
        return x, fp


def extract_vae_features(encoder, x, feature_type: str):
    feature_type = feature_type.strip().lower()

    if feature_type == "mu":
        feat = encoder.encode(x)
        return feat

    if feature_type == "fc":
        h = encoder.encoder(x)
        h = torch.flatten(h, start_dim=1)
        feat = encoder.fc(h)
        return feat

    raise ValueError(f"Unknown feature_type: {feature_type}. Use 'mu' or 'fc'.")


@torch.no_grad()
def precompute_split(
    frames_root: str,
    out_dir: str,
    ckpt_path: str,
    feature_type: str = "mu",
    device: str = "cuda",
    img_size: int = 128,
    frames_per_video: int = 175,
    fps: int = 25,
    t_start: float = 1.5,
    t_end: float = 8.5,
    batch_size: int = 64,
    num_workers: int = 4,
    l2_norm: bool = False,
    cfg=None,
):
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob(os.path.join(frames_root, "**", "*.jpg"), recursive=True))
    files = [p for p in files if label_from_filename(p) in ("pain", "ekel")]

    if frames_per_video > 0:
        files = select_even_frames_per_video(
            files=files,
            frames_per_video=frames_per_video,
            fps=fps,
            t_start=t_start,
            t_end=t_end,
        )
 
    by_vid = defaultdict(list)
    for p in files:
        by_vid[video_id_from_path(p)].append(p)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    encoder, _ = load_frozen_vae_encoder(ckpt_path, dev, cfg)
    encoder.eval()

    print(f"Using feature_type = {feature_type}")
    print(f"Found {len(by_vid)} videos in {frames_root}")

    for i, (vid, paths) in enumerate(sorted(by_vid.items()), start=1):
        paths = sorted(paths)

        y_str = label_from_filename(paths[0])
        y = 0 if y_str == "pain" else 1

        ds = FlatFrameDataset(paths, img_size=img_size)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        feats = []
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)

            feat = extract_vae_features(
                encoder=encoder,
                x=x,
                feature_type=feature_type,
            )

            if l2_norm:
                feat = F.normalize(feat, dim=1)

            feats.append(feat.detach().cpu())

        feat_seq = torch.cat(feats, dim=0)

        out = {
            "x": feat_seq,
            feature_type: feat_seq,
            "y": y,
            "video_id": vid,
            "feature_type": feature_type,
        }
        torch.save(out, os.path.join(out_dir, f"{vid}.pt"))

        if i % 50 == 0 or i == len(by_vid):
            print(f"[{i}/{len(by_vid)}] saved: {vid}.pt")

    print(f"Saved {feature_type}-sequences to: {out_dir}")


@torch.no_grad()
def precompute_samples(
    samples,
    out_dir: str,
    ckpt_path: str,
    feature_type: str = "mu",
    device: str = "cuda",
    img_size: int = 128,
    batch_size: int = 64,
    num_workers: int = 4,
    l2_norm: bool = False,
    cfg=None,
):
    """
    Precompute feature sequences for an already selected list of VideoSample objects

    Used for k-fold:
    - frame selection already happened in kfold_data.collect_frame_samples()
    - person-wise split already happened in run_personwise_kfold.py
    - this function only encodes exactly those samples
    """
    os.makedirs(out_dir, exist_ok=True)

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    encoder, _ = load_frozen_vae_encoder(ckpt_path, dev, cfg)    
    encoder.eval()

    print(f"Using feature_type = {feature_type}")
    print(f"Found {len(samples)} videos for k-fold precompute")
    print(f"Saving to: {out_dir}")

    for i, sample in enumerate(samples, start=1):
        if sample.frame_paths is None:
            raise RuntimeError(f"Sample {sample.video_id} has no frame_paths.")

        paths = list(sample.frame_paths)
        ds = FlatFrameDataset(paths, img_size=img_size)
        dl = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        feats = []
        for x, _ in dl:
            x = x.to(dev, non_blocking=True)

            feat = extract_vae_features(
                encoder=encoder,
                x=x,
                feature_type=feature_type,
            )

            if l2_norm:
                feat = F.normalize(feat, dim=1)

            feats.append(feat.detach().cpu())

        feat_seq = torch.cat(feats, dim=0)

        out = {
            "x": feat_seq,
            feature_type: feat_seq,
            "y": int(sample.y),
            "video_id": sample.video_id,
            "subject_id": sample.subject_id,
            "label": sample.label,
            "feature_type": feature_type,
            "vae_checkpoint_path": ckpt_path,
        }

        torch.save(out, os.path.join(out_dir, f"{sample.video_id}.pt"))

        if i % 50 == 0 or i == len(samples):
            print(f"[{i}/{len(samples)}] saved: {sample.video_id}.pt")

    print(f"Saved {feature_type}-sequences to: {out_dir}")


def build_output_base_dir(cfg):
    vae_name = cfg["vae"].get("model_name", "vae_model")
    feature_type = cfg["model"].get("feature_type", "mu").lower()
    return os.path.join("data", "feature_sequences", f"{vae_name}_{feature_type}")


def main(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    frames_root = cfg["data"]["frames_root"]
    ckpt_path = cfg["vae"]["checkpoint_path"]
    feature_type = cfg["model"].get("feature_type", "mu").lower()

    out_base = build_output_base_dir(cfg)

    print(f"Config           : {config_path}")
    print(f"VAE checkpoint   : {ckpt_path}")
    print(f"Feature type     : {feature_type}")
    print(f"Frames root      : {frames_root}")
    print(f"Output base dir  : {out_base}")

    for split in ["train", "val", "test"]:
        precompute_split(
            frames_root=os.path.join(frames_root, split),
            out_dir=os.path.join(out_base, split),
            ckpt_path=ckpt_path,
            feature_type=feature_type,
            device=cfg["training"].get("device", "cuda"),
            img_size=cfg["data"].get("img_size", 128),
            frames_per_video=cfg["data"].get("frames_per_video", 40),
            fps=cfg["data"].get("fps", 25),
            t_start=cfg["data"].get("t_start", 1.5),
            t_end=cfg["data"].get("t_end", 8.5),
            batch_size=64,
            num_workers=cfg["data"].get("num_workers", 4),
            l2_norm=False,
            cfg=cfg,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    main(args.config)