#!/usr/bin/env python3

# python -m src.vae.evaluation.linear_probe_vae --config path/to/eval_config.yaml

import os
import sys
import pathlib

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.insert(0, PROJECT_ROOT)

import json
import random
from collections import defaultdict
from glob import glob

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms

from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE
from extern.utils.early_stopping import EarlyStopper
from src.vae.configs.vae_config import parse_args
from src.utils.frame_indexing import (
    label_from_filename,
    select_even_frames_per_video,
    video_id_from_path,
)

"""
Linear probing on frozen Beta-TCVAE encoder (mu embeddings).

train_level = "frame":   train on individual frame embeddings
train_level = "video":   train on mean-pooled video embeddings

Evaluation always reports video-level metrics.
Frame-level metrics are only reported when train_level == "frame".
"""


def set_seed(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FrameDataset(Dataset):
    def __init__(self, files: list[str], transform):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fp = self.files[idx]
        with Image.open(fp) as img:
            if img.mode != "RGB":
                img = img.convert("RGB")
            x = self.transform(img)

        label_str = label_from_filename(fp)
        if label_str not in ("pain", "ekel"):
            raise ValueError(f"Unexpected label '{label_str}' for file: {fp}")

        y = 0 if label_str == "pain" else 1
        return x, y, fp


def get_files(
    split_root: str,
    frames_per_video: int | None,
    fps: int,
    t_start: float | None,
    t_end: float | None,
    select_frame_at_sec: float | None,
) -> list[str]:
    files = sorted(glob(os.path.join(split_root, "**", "*.jpg"), recursive=True))
    files = [p for p in files if label_from_filename(p) in ("pain", "ekel")]

    if select_frame_at_sec is not None:
        target_idx = int(select_frame_at_sec * fps)

        by_vid: dict[str, list[str]] = defaultdict(list)
        for p in files:
            by_vid[video_id_from_path(p)].append(p)

        selected = []
        for paths in by_vid.values():
            paths = sorted(paths)
            if not paths:
                continue
            idx = min(target_idx, len(paths) - 1)
            selected.append(paths[idx])

        return sorted(selected)

    if frames_per_video is not None and frames_per_video > 0:
        files = select_even_frames_per_video(
            files=files,
            frames_per_video=frames_per_video,
            fps=fps,
            t_start=t_start,
            t_end=t_end,
        )

    return files


def make_image_loader(files: list[str], transform, batch_size: int, num_workers: int) -> DataLoader:
    return DataLoader(
        FrameDataset(files, transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def load_encoder(cfg, ckpt_path: str, device: torch.device):
    state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    model = BetaTCVAE(
        in_channels=cfg.model.in_channels,
        latent_dim=cfg.model.latent_dim,
        hidden_dims=cfg.model.hidden_dims,
        anneal_steps=1,
        alpha=cfg.model.alpha,
        beta=cfg.model.beta,
        gamma=cfg.model.gamma,
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    for p in model.parameters():
        p.requires_grad_(False)

    return model, cfg.model.latent_dim


@torch.no_grad()
def encode_mu(encoder, x: torch.Tensor, l2_norm: bool = True) -> torch.Tensor:
    mu, _ = encoder.encode(x)
    return F.normalize(mu, dim=1) if l2_norm else mu


@torch.no_grad()
def collect_embeddings(
    encoder, loader: DataLoader, device: torch.device, l2_norm: bool = True
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    mus, ys, paths = [], [], []
    for x, y, fp in loader:
        mu = encode_mu(encoder, x.to(device, non_blocking=True), l2_norm=l2_norm)
        mus.append(mu.cpu())
        ys.append(y)
        paths.extend(fp)

    return torch.cat(mus), torch.cat(ys).long(), paths


def pool_by_video(
    mu: torch.Tensor, y: torch.Tensor, paths: list[str]
) -> tuple[torch.Tensor, torch.Tensor]:
    by_vid: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(paths):
        by_vid[video_id_from_path(p)].append(i)

    mu_v, y_v = [], []
    for idxs in by_vid.values():
        t = torch.tensor(idxs, dtype=torch.long)
        mu_v.append(mu[t].mean(dim=0))
        y_v.append(torch.mode(y[t]).values.item())

    return torch.stack(mu_v), torch.tensor(y_v, dtype=torch.long)


def make_feature_loaders(
    encoder,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    train_level: str,
    l2_norm: bool,
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    train_mu, train_y, train_paths = collect_embeddings(encoder, train_loader, device, l2_norm)
    val_mu_f, val_y_f, val_paths   = collect_embeddings(encoder, val_loader,   device, l2_norm)

    if train_level == "frame":
        train_ds = TensorDataset(train_mu, train_y)
    elif train_level == "video":
        mu_v, y_v = pool_by_video(train_mu, train_y, train_paths)
        train_ds = TensorDataset(mu_v, y_v)
    else:
        raise ValueError(f"Unknown train_level: {train_level!r}")

    val_mu_v, val_y_v = pool_by_video(val_mu_f, val_y_f, val_paths)
    val_ds = TensorDataset(val_mu_v, val_y_v)

    loader_kwargs = dict(num_workers=0, pin_memory=True, drop_last=False)
    train_fl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **loader_kwargs)
    val_fl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **loader_kwargs)

    return train_fl, val_fl


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


def eval_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(x)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(y.cpu().tolist())

    acc = sum(int(p == t) for p, t in zip(all_preds, all_targets)) / max(1, len(all_targets))
    f1 = f1_score(all_targets, all_preds, average="macro")
    return acc, f1

def resolve_linear_probe_sampling(cfg):
    lp_cfg = cfg.evaluation.linear_probe

    frames_per_video = (
        lp_cfg.frames_per_video
        if lp_cfg.frames_per_video is not None
        else cfg.data.frames_per_video
    )

    fps = (
        lp_cfg.fps
        if lp_cfg.fps is not None
        else cfg.data.fps
    )

    t_start = (
        lp_cfg.t_start
        if lp_cfg.t_start is not None
        else cfg.data.t_start
    )

    t_end = (
        lp_cfg.t_end
        if lp_cfg.t_end is not None
        else cfg.data.t_end
    )

    select_frame_at_sec = (
        lp_cfg.select_frame_at_sec
        if lp_cfg.select_frame_at_sec is not None
        else cfg.data.select_frame_at_sec
    )

    return frames_per_video, fps, t_start, t_end, select_frame_at_sec

def main():
    cfg = parse_args()
    lp_cfg = cfg.evaluation.linear_probe

    set_seed(lp_cfg.seed)
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((cfg.data.img_size, cfg.data.img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    frames_per_video, fps, t_start, t_end, select_frame_at_sec = resolve_linear_probe_sampling(cfg)

    train_files = get_files(
        split_root=os.path.join(cfg.data.frames_root, "train"),
        frames_per_video=frames_per_video,
        fps=fps,
        t_start=t_start,
        t_end=t_end,
        select_frame_at_sec=select_frame_at_sec,
    )
    val_files = get_files(
        split_root=os.path.join(cfg.data.frames_root, "val"),
        frames_per_video=frames_per_video,
        fps=fps,
        t_start=t_start,
        t_end=t_end,
        select_frame_at_sec=select_frame_at_sec,
    )
    test_files = get_files(
        split_root=os.path.join(cfg.data.frames_root, "test"),
        frames_per_video=frames_per_video,
        fps=fps,
        t_start=t_start,
        t_end=t_end,
        select_frame_at_sec=select_frame_at_sec,
    )

    train_loader = make_image_loader(train_files, transform, lp_cfg.batch_size, lp_cfg.num_workers)
    val_loader   = make_image_loader(val_files,   transform, lp_cfg.batch_size, lp_cfg.num_workers)
    test_loader  = make_image_loader(test_files,  transform, lp_cfg.batch_size, lp_cfg.num_workers)

    encoder, feat_dim = load_encoder(cfg, lp_cfg.ckpt_path, device)

    train_fl, val_fl = make_feature_loaders(
        encoder=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        train_level=lp_cfg.train_level,
        l2_norm=lp_cfg.l2_norm,
        batch_size=lp_cfg.batch_size,
    )

    test_mu_all, test_y_all, test_paths = collect_embeddings(
        encoder, test_loader, device, l2_norm=lp_cfg.l2_norm
    )
    test_mu_v, test_y_v = pool_by_video(test_mu_all, test_y_all, test_paths)
    test_fl = DataLoader(
        TensorDataset(test_mu_v, test_y_v),
        batch_size=lp_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )

    probe = LinearProbe(feat_dim, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lp_cfg.lr)
    stopper = EarlyStopper(
        patience=lp_cfg.patience,
        threshold=0.0,
        mode="max",
    )

    # Namen-Logik
    ckpt_path_obj = pathlib.Path(lp_cfg.ckpt_path)
    model_name = ckpt_path_obj.parent.name
    epoch_name = ckpt_path_obj.stem # Extrahiert z.B. "vae_epoch_5"
    model_id = model_name.split('_')[0] if '_' in model_name else "model"

    # Zielpfad unter vae_eval
    out_dir = os.path.join(cfg.evaluation.out_dir, model_name, "linear_probe")
    os.makedirs(out_dir, exist_ok=True)
    
    # Dateiname jetzt inklusive Epoche
    metrics_filename = f"metrics_{model_id}_{epoch_name}_seed{lp_cfg.seed}.json"
    metrics_path = os.path.join(out_dir, metrics_filename)

    writer = SummaryWriter(log_dir=os.path.join(out_dir, f"tensorboard_{epoch_name}_s{lp_cfg.seed}"))

    best_val_f1 = -1.0
    best_state = None

    for epoch in range(lp_cfg.epochs):
        probe.train()
        for step, (x, y) in enumerate(train_fl, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = probe(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            if step % lp_cfg.log_every == 0:
                writer.add_scalar("train/loss", loss.item(), epoch * len(train_fl) + step)

        val_acc, val_f1 = eval_loader(probe, val_fl, device)
        writer.add_scalar("val/acc", val_acc, epoch + 1)
        writer.add_scalar("val/f1_macro", val_f1, epoch + 1)

        print(f"Epoch {epoch + 1}/{lp_cfg.epochs} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

        if stopper.step(val_f1):
            print("Early stopping triggered.")
            break

    if best_state is not None:
        probe.load_state_dict(best_state)

    test_acc, test_f1 = eval_loader(probe, test_fl, device)

    results = {
        "model_id": model_id,
        "epoch": epoch_name,
        "seed": lp_cfg.seed,
        "train_level": lp_cfg.train_level,
        "l2_norm": lp_cfg.l2_norm,
        "val_best_f1_macro": best_val_f1,
        "test_video_acc": test_acc,
        "test_video_f1_macro": test_f1,
        "frames_per_video": frames_per_video,
        "fps": fps,
        "t_start": t_start,
        "t_end": t_end,
        "select_frame_at_sec": select_frame_at_sec,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Results saved to: {metrics_path}")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    writer.close()


if __name__ == "__main__":
    main()