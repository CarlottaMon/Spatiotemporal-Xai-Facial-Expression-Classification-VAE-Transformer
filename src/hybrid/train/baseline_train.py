"""
Shared training utilities for frozen and partially unfrozen Transformer models.

This script provides reproducibility setup, run naming, configuration export,
dataset-size reporting, epoch-level training and evaluation, and the common
training loop used by the Transformer training scripts.
"""

import os
import random
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import f1_score
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from extern.utils.early_stopping import EarlyStopper


# tensorboard --logdir /home/monath/ma-carlotta-monath/data/output/transformer/transformer_model --port 6006


# Reproducibility / Seeds
def set_seed(seed: int):
    """Set random seeds for reproducible training."""
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_run_name(cfg):
    """Build a descriptive run name from the model and training configuration."""
    base = f"model{cfg.logging.model_number}_{cfg.experiment.encoder_state}"

    if cfg.training.lr_transformer is not None:
        return (
            f"{base}_"
            f"d{cfg.model.d_model}_"
            f"h{cfg.model.nhead}_"
            f"l{cfg.model.num_layers}_"
            f"ff{cfg.model.dim_feedforward}_"
            f"lrT{cfg.training.lr_transformer}_"
            f"lrF{cfg.training.lr_encoder}_"
            f"seed{cfg.training.seed}"
        )
    else:
        return (
            f"{base}_"
            f"d{cfg.model.d_model}_"
            f"h{cfg.model.nhead}_"
            f"l{cfg.model.num_layers}_"
            f"ff{cfg.model.dim_feedforward}_"
            f"lr{cfg.training.lr}_"
            f"seed{cfg.training.seed}"
        )


def save_config_as_yaml(cfg, save_path: str, extra: dict | None = None):
    """
    Save the training configuration and optional run metadata as YAML.

    Path-like objects and configuration containers are converted into
    YAML-compatible Python types before writing the file.
    """
    def make_yaml_safe(obj):
        if isinstance(obj, dict):
            return {k: make_yaml_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [make_yaml_safe(v) for v in obj]
        if isinstance(obj, tuple):
            return [make_yaml_safe(v) for v in obj]
        if isinstance(obj, SimpleNamespace):
            return {k: make_yaml_safe(v) for k, v in vars(obj).items()}
        if hasattr(obj, "__dict__") and not isinstance(obj, type):
            try:
                return {k: make_yaml_safe(v) for k, v in vars(obj).items()}
            except Exception:
                pass
        if hasattr(obj, "__fspath__"):
            return os.fspath(obj)
        return obj

    if hasattr(cfg, "as_dict"):
        cfg_dict = cfg.as_dict()
    elif hasattr(cfg, "__dict__"):
        cfg_dict = vars(cfg)
    else:
        cfg_dict = dict(cfg)

    if extra is not None:
        cfg_dict = {
            "config": cfg_dict,
            "run_info": extra,
        }

    cfg_dict = make_yaml_safe(cfg_dict)

    with open(save_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_dict, f, sort_keys=False, allow_unicode=True)



def count_dataset_items(loader):
    """
    Count videos and stored sequence positions represented by a data loader.

    For frame-based datasets, sequence lengths are obtained from the selected
    frame paths. For frozen datasets, sequence lengths are read from the
    precomputed .pt files.

    Repeated source-frame positions are counted separately because this reports
    the stored sequence length, not the number of distinct source frames.

    Returns a dictionary with n_videos and n_frames.
    """
    dataset = getattr(loader, "dataset", None)
    if dataset is None:
        return None

    info = {
        "n_videos": len(dataset),
        "n_frames": None,
    }

    samples = getattr(dataset, "samples", None)
    pt_paths = []

    # Case 1: frame-based datasets
    if samples is not None:
        n_frames = 0
        found_frame_paths = False

        for sample in samples:
            # k-fold partially unfrozen datasets: VideoSample.frame_paths
            frame_paths = getattr(sample, "frame_paths", None)
            if frame_paths is not None:
                found_frame_paths = True
                n_frames += len(frame_paths)
                continue

            # normal partially unfrozen datasets: (frame_paths, label)
            if isinstance(sample, (tuple, list)) and len(sample) > 0:
                paths = sample[0]
                if isinstance(paths, (tuple, list)) and all(
                    isinstance(path, (str, os.PathLike)) for path in paths
                ):
                    found_frame_paths = True
                    n_frames += len(paths)
                    continue

            # k-fold frozen datasets: VideoSample.sequence_path
            sequence_path = getattr(sample, "sequence_path", None)
            if sequence_path is not None:
                path = os.fspath(sequence_path)
                if path.endswith(".pt"):
                    pt_paths.append(path)

        if found_frame_paths:
            info["n_frames"] = n_frames
            return info

    # Case 2: frozen datasets with precomputed .pt sequences
    candidate_attrs = [
        "files",
        "paths",
        "file_paths",
        "sequence_paths",
        "pt_files",
    ]

    for attr in candidate_attrs:
        values = getattr(dataset, attr, None)
        if values is None:
            continue

        if isinstance(values, (str, os.PathLike)):
            values = [values]

        for value in values:
            path = None

            if isinstance(value, (str, os.PathLike)):
                path = os.fspath(value)
            else:
                sequence_path = getattr(value, "sequence_path", None)
                if sequence_path is not None:
                    path = os.fspath(sequence_path)

            if path is not None and path.endswith(".pt"):
                pt_paths.append(path)

    root_dir = getattr(dataset, "root_dir", None)
    if root_dir is not None and not pt_paths:
        root_dir = os.fspath(root_dir)

        for name in sorted(os.listdir(root_dir)):
            path = os.path.join(root_dir, name)
            if path.endswith(".pt"):
                pt_paths.append(path)

    if pt_paths:
        n_frames = 0

        # Avoid counting the same precomputed sequence twice.
        for path in sorted(set(pt_paths)):
            obj = torch.load(path, map_location="cpu")

            x = None
            for key in ["x", "mu", "fc"]:
                if isinstance(obj, dict) and key in obj:
                    x = obj[key]
                    break

            if x is None:
                continue

            n_frames += int(x.shape[0])

        info["n_frames"] = n_frames

    return info


def run_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int | None = None,
    total_epochs: int | None = None,
    split_name: str = "Train",
    num_classes: int = 1,
):
    """
    Run one training or evaluation epoch.

    If optimizer is None, the model is evaluated without parameter updates.
    If an optimizer is provided, gradients are computed and model parameters
    are updated.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    loss_sum = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    if epoch is not None and total_epochs is not None:
        desc = f"{split_name} {epoch + 1}/{total_epochs}"
    else:
        desc = split_name

    pbar = tqdm(loader, desc=desc)

    with torch.set_grad_enabled(is_train):
        for batch in pbar:
            if len(batch) == 4:
                x, y, mask, video_ids = batch
            elif len(batch) == 3:
                x, y, mask = batch
            else:
                raise ValueError(f"Unexpected batch format with length {len(batch)}")

            x = x.to(device)
            mask = mask.to(device)

            logits = model(x, mask=mask)

            if num_classes == 1:
                y = y.float().unsqueeze(1).to(device)
                loss = criterion(logits, y)
                preds = (torch.sigmoid(logits) > 0.5).long().squeeze(1)
                y_long = y.long().squeeze(1)
            else:
                y_squeezed = y.long().squeeze(1) if y.dim() > 1 else y.long()
                y_squeezed = y_squeezed.to(device)
                loss = criterion(logits, y_squeezed)
                preds = logits.argmax(dim=1)
                y_long = y_squeezed

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            loss_sum += loss.item()

            correct += (preds == y_long).sum().item()
            total += y_long.size(0)

            all_preds.extend(preds.detach().cpu().tolist())
            all_targets.extend(y_long.detach().cpu().tolist())

            pbar.set_postfix(loss=f"{loss.item():.4f}")

    mean_loss = loss_sum / len(loader)
    accuracy = correct / total
    f1_macro = f1_score(all_targets, all_preds, average="macro")

    return mean_loss, accuracy, f1_macro


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    optimizer_param_groups,
    device: torch.device,
    cfg,
):
    """
    Train and evaluate a frozen or partially unfrozen Transformer model.

    Expects:
    - loaders returning (x, y, mask)
    - model forward: model(x, mask=mask)

    The best model checkpoint is selected based on validation Macro-F1.
    After training, the best checkpoint is restored and evaluated on the
    test set.
    """
    run_name = build_run_name(cfg)
    run_dir = os.path.join(cfg.logging.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = os.path.join(run_dir, "tensorboard", run_name)
    writer = SummaryWriter(log_dir=log_dir)

    num_classes = cfg.model.num_classes
    if num_classes == 1:
        criterion = nn.BCEWithLogitsLoss()
    elif num_classes == 2:
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported num_classes: {num_classes}")

    optimizer = torch.optim.AdamW(
        optimizer_param_groups,
        weight_decay=cfg.training.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=cfg.scheduler.mode,
        factor=cfg.scheduler.factor,
        patience=cfg.scheduler.patience,
        min_lr=cfg.scheduler.min_lr,
    )

    stopper = EarlyStopper(
        patience=cfg.early_stopping.patience,
        threshold=cfg.early_stopping.threshold,
        mode=cfg.early_stopping.mode,
    )

    best_model_path = os.path.join(run_dir, f"{run_name}_best_model.pt")
    best_val_f1 = -1.0
    best_epoch = None
    stopped_epoch = None

    print("Start training\n")
    print(f"TensorBoard log dir: {log_dir}")

    for epoch in range(cfg.training.epochs):
        train_loss, train_acc, train_f1 = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            epoch=epoch,
            total_epochs=cfg.training.epochs,
            split_name="Train",
            device=device,
            optimizer=optimizer,
            num_classes=num_classes,
        )

        val_loss, val_acc, val_f1 = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            epoch=epoch,
            total_epochs=cfg.training.epochs,
            split_name="Val",
            num_classes=num_classes,
        )

        scheduler.step(val_f1)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1}/{cfg.training.epochs} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f} | val_f1={val_f1:.4f} | lr={current_lr:.6f}"
        )

        writer.add_scalar("Loss/train", train_loss, epoch + 1)
        writer.add_scalar("Loss/val", val_loss, epoch + 1)
        writer.add_scalar("Accuracy/train", train_acc, epoch + 1)
        writer.add_scalar("Accuracy/val", val_acc, epoch + 1)
        writer.add_scalar("LR", current_lr, epoch + 1)
        writer.add_scalar("F1/train", train_f1, epoch + 1)
        writer.add_scalar("F1/val", val_f1, epoch + 1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": val_f1,
                },
                best_model_path,
            )
            print(f"Saved new best model to: {best_model_path}")

        """
        if (epoch + 1) % 5 == 0:
            checkpoint_path = os.path.join(run_dir, f"{run_name}_epoch_{epoch + 1}.pt")
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_f1": val_f1,
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint: {checkpoint_path}")
        """

        stopper.step(val_f1)
        if stopper.early_stop:
            stopped_epoch = epoch + 1
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    if stopped_epoch is None:
        stopped_epoch = epoch + 1

    print("\nTraining finished")
    print(f"Best val F1: {best_val_f1:.4f}")
    print("Timestamp:", timestamp)

    test_loss = None
    test_acc = None
    test_f1 = None

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_loss, test_acc, test_f1 = run_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            optimizer=None,
            split_name="Test",
            num_classes=num_classes,
        )

        print(
            f"Test loss={test_loss:.4f} | Test acc={test_acc:.4f} | Test f1={test_f1:.4f}"
        )

        writer.add_scalar("Loss/test", test_loss, 1)
        writer.add_scalar("Accuracy/test", test_acc, 1)
        writer.add_scalar("F1/test", test_f1, 1)

    config_final_path = os.path.join(run_dir, f"{run_name}_config.yaml")

    if getattr(cfg, "xai", None) is None:
        cfg.xai = SimpleNamespace(
            video_id=None,
            split="test",
            out_root="data/output/xai",
            save_frames=True,
            save_video=True,
            save_json=True,
            topk=5,
            ig_steps=50,
        )

    train_data_info = count_dataset_items(train_loader)
    val_data_info = count_dataset_items(val_loader)
    test_data_info = count_dataset_items(test_loader)

    save_config_as_yaml(
        cfg,
        config_final_path,
        extra={
            "timestamp": timestamp,
            "tensorboard_log_dir": log_dir,
            "best_model_path": best_model_path,
            "best_val_f1": float(best_val_f1),
            "best_epoch": int(best_epoch) if best_epoch is not None else None,
            "stopped_epoch": int(stopped_epoch) if stopped_epoch is not None else None,
            "test_loss": float(test_loss) if test_loss is not None else None,
            "test_acc": float(test_acc) if test_acc is not None else None,
            "test_f1": float(test_f1) if test_f1 is not None else None,
            "train_data": train_data_info,
            "val_data": val_data_info,
            "test_data": test_data_info,
        },
    )

    writer.close()

    return {
        "best_model_path": best_model_path,
        "best_val_f1": float(best_val_f1),
        "test_loss": float(test_loss) if test_loss is not None else None,
        "test_acc": float(test_acc) if test_acc is not None else None,
        "test_f1": float(test_f1) if test_f1 is not None else None,
    }