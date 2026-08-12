"""
Train fold-specific VAE models for cross-validation

Workflow:
- Build a frame-level dataset from the training and validation videos of one fold
- Flatten all frame paths belonging to the selected fold samples
- Apply the same image preprocessing used by the hybrid training pipeline
- Build the Beta-TCVAE architecture expected by the later VAE-Transformer model
- Train the VAE only on the training portion of the current fold
- Evaluate validation loss after every epoch
- Use validation loss for checkpoint selection and early stopping
- Clip VAE gradients during optimization
- Log training and validation metrics to TensorBoard
- Save the best fold-specific VAE checkpoint
- Save training history and summary metadata as JSON

The fold test data are not used during VAE training in order to avoid
cross-validation data leakage
"""


from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE

from src.hybrid.cross_validation.kfold_data import (
    VideoSample,
    flatten_frame_paths,
    make_frame_transform,
)
from src.hybrid.cross_validation.kfold_utils import save_json


class FoldVAEFrameDataset(Dataset):
    """
    Frame dataset for fold-wise VAE training
    to prevent data leakage
    """

    def __init__(self, samples: list[VideoSample], img_size: int):
        self.frame_paths = flatten_frame_paths(samples)
        self.transform = make_frame_transform(img_size)

    def __len__(self) -> int:
        return len(self.frame_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = self.frame_paths[idx]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB"))


def build_fold_vae(cfg: SimpleNamespace, device: torch.device) -> BetaTCVAE:
    """
    Build the same VAE architecture that train_part_unfrozen.py later loads.

    This must stay aligned with load_vae_from_checkpoint().
    """
    return BetaTCVAE(
        img_size=cfg.vae.img_size,
        latent_dim=cfg.vae.latent_dim,
        in_channels=cfg.vae.in_channels,
        hidden_dims=cfg.vae.hidden_dims,
        beta=cfg.vae.beta,
    ).to(device)


def unpack_vae_output(output):
    """
    Keep this small and explicit because BetaTCVAE implementations differ slightly.
    Expected common format:
        recon, x_in, mu, logvar, z
    """
    if isinstance(output, (list, tuple)) and len(output) >= 5:
        return output[:5]

    raise RuntimeError(
        "Unexpected VAE output format. Expected at least "
        "(recon, x_in, mu, logvar, z)."
    )


def compute_vae_loss(model, output, batch_size: int, train_dataset_size: int):
    recon, x_in, mu, logvar, z = unpack_vae_output(output)
    m_n = batch_size / train_dataset_size

    loss_dict = model.loss_function(
        recon,
        x_in,
        mu,
        logvar,
        z,
        M_N=m_n,
    )

    if isinstance(loss_dict, dict):
        return loss_dict["loss"], loss_dict

    return loss_dict, {"loss": loss_dict}


def run_vae_epoch(
    model,
    loader: DataLoader,
    train_dataset_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> dict:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    sums: dict[str, float] = {}
    n_batches = 0

    with torch.set_grad_enabled(is_train):
        for x in tqdm(loader, leave=False):
            x = x.to(device, non_blocking=True)

            output = model(x)
            loss, loss_dict = compute_vae_loss(
                model=model,
                output=output,
                batch_size=x.size(0),
                train_dataset_size=train_dataset_size,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("VAE loss became NaN or Inf.")

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            for key, value in loss_dict.items():
                if torch.is_tensor(value):
                    value = value.detach().item()
                if isinstance(value, (int, float)):
                    sums[key] = sums.get(key, 0.0) + float(value)

            n_batches += 1

    if n_batches == 0:
        raise RuntimeError("No VAE batches processed.")

    return {key: value / n_batches for key, value in sums.items()}


def train_fold_vae(
    cfg: SimpleNamespace,
    train_samples: list[VideoSample],
    val_samples: list[VideoSample],
    fold_dir: Path,
    device: torch.device,
) -> str:
    """
    Train one fold-specific VAE.

    Uses:
        train_samples -> optimization
        val_samples   -> early stopping / model selection
        test_samples  -> never used here
    """
    vae_dir = fold_dir / "vae"
    vae_dir.mkdir(parents=True, exist_ok=True)

    train_ds = FoldVAEFrameDataset(train_samples, img_size=cfg.data.img_size)
    val_ds = FoldVAEFrameDataset(val_samples, img_size=cfg.data.img_size)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.data.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    model = build_fold_vae(cfg, device)

    lr_vae = getattr(cfg.training, "lr_vae", None)
    if lr_vae is None:
        raise ValueError("No VAE learning rate found. Set training.lr_vae.")

    vae_epochs = getattr(cfg.training, "vae_epochs", None)
    if vae_epochs is None:
        raise ValueError("No VAE epoch number found. Set training.vae_epochs.")

    vae_patience = getattr(cfg.training, "vae_patience", None)
    if vae_patience is None:
        raise ValueError("No VAE patience found. Set training.vae_patience.")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr_vae,
        weight_decay=cfg.training.weight_decay,
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    best_path = vae_dir / "vae_best.pt"
    history: list[dict] = []

    tb_dir = vae_dir / "tensorboard"
    writer = SummaryWriter(log_dir=str(tb_dir))

    for epoch in range(vae_epochs):
        print(f"\n[Fold VAE] Epoch {epoch + 1}/{vae_epochs}")

        train_metrics = run_vae_epoch(
            model=model,
            loader=train_loader,
            train_dataset_size=len(train_ds),
            device=device,
            optimizer=optimizer,
        )

        val_metrics = run_vae_epoch(
            model=model,
            loader=val_loader,
            train_dataset_size=len(train_ds),
            device=device,
            optimizer=None,
        )

        train_loss = train_metrics["loss"]
        val_loss = val_metrics["loss"]

        writer.add_scalar("VAE/Loss/train", train_loss, epoch + 1)
        writer.add_scalar("VAE/Loss/val", val_loss, epoch + 1)
        writer.add_scalar("VAE/LR", lr_vae, epoch + 1)

        for key, value in train_metrics.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f"VAE_train/{key}", value, epoch + 1)

        for key, value in val_metrics.items():
            if isinstance(value, (int, float)):
                writer.add_scalar(f"VAE_val/{key}", value, epoch + 1)
                
        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss_before_epoch": best_val_loss,
        }
        history.append(row)

        print(
            f"[Fold VAE] train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"best_val_loss={best_val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(model.state_dict(), best_path)

            save_json(
                {
                    "best_val_loss": best_val_loss,
                    "best_epoch": epoch + 1,
                    "checkpoint_path": str(best_path),
                    "n_train_frames": len(train_ds),
                    "n_val_frames": len(val_ds),
                    "lr_vae": lr_vae,
                    "vae_epochs": vae_epochs,
                    "vae_patience": vae_patience,
                },
                vae_dir / "vae_summary.json",
            )
        else:
            epochs_without_improvement += 1

        save_json(history, vae_dir / "vae_history.json")

        if epochs_without_improvement >= vae_patience:
            print(f"[Fold VAE] Early stopping after epoch {epoch + 1}")
            break

    writer.close()

    if not best_path.exists():
        raise RuntimeError("Fold VAE training finished without saving a checkpoint.")

    return str(best_path)