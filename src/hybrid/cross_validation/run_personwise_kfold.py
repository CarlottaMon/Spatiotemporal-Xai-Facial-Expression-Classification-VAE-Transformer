#!/usr/bin/env python3
"""
Person-wise stratified k-fold evaluation for hybrid Transformer models

"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import precision_recall_fscore_support

from src.hybrid.evaluation.evaluate_core import run_evaluation, save_results_in_json
from src.transformer.model.temporal_transformer_classifier import TemporalTransformerClassifier
from src.hybrid.model.vae_transformer import VAETransformerModel
from src.hybrid.train.baseline_train import train_model
from src.hybrid.cross_validation.kfold_vae import train_fold_vae
from src.hybrid.preprocess.precompute_vae_features import precompute_samples
from src.hybrid.cross_validation.kfold_data import collect_frame_samples, VideoSample
from src.hybrid.train.train_part_unfrozen import (
    load_vae_from_checkpoint,
    unfreeze_last_vae_layers,
)

from src.hybrid.cross_validation.kfold_data import (
    collect_samples,
    describe_samples,
    make_fold_loaders,
    make_outer_folds,
    split_train_val_personwise,
)
from src.hybrid.cross_validation.kfold_utils import (
    ensure_xai_defaults,
    get_encoder_state,
    is_part_unfrozen,
    load_yaml_config,
    make_kfold_output_root,
    namespace_to_dict,
    save_json,
    seed_everything,
)


def build_transformer(cfg: SimpleNamespace, device: torch.device) -> TemporalTransformerClassifier:
    return TemporalTransformerClassifier(
        input_dim=cfg.model.input_dim,
        d_model=cfg.model.d_model,
        nhead=cfg.model.nhead,
        num_layers=cfg.model.num_layers,
        dim_feedforward=cfg.model.dim_feedforward,
        dropout=cfg.model.dropout,
        max_len=cfg.model.max_len,
        qkv_bias=cfg.model.qkv_bias,
        num_classes=cfg.model.num_classes,
        pooling=cfg.model.pooling,
        head_layers=cfg.model.head_layers,
    ).to(device)

def build_model_and_optimizer_groups(cfg: SimpleNamespace, device: torch.device):
    if is_part_unfrozen(cfg):
        lr_transformer = getattr(cfg.training, "lr_transformer", None)
        if lr_transformer is None:
            raise ValueError("No Transformer learning rate found. Set training.lr_transformer.")

        lr_encoder = getattr(cfg.training, "lr_encoder", None)
        if lr_encoder is None:
            raise ValueError("No encoder learning rate found. Set training.lr_encoder.")

        vae_model = load_vae_from_checkpoint(cfg, device)
        unfreeze_last_vae_layers(vae_model, cfg)

        transformer_model = build_transformer(cfg, device)

        model = VAETransformerModel(
            vae_model=vae_model,
            transformer_model=transformer_model,
            feature_type=cfg.model.feature_type,
        ).to(device)

        vae_params = [p for p in model.vae_model.parameters() if p.requires_grad]

        if not vae_params:
            raise ValueError("No trainable VAE parameters found for partially unfrozen model.")

        return model, [
            {"params": model.transformer_model.parameters(), "lr": lr_transformer},
            {"params": vae_params, "lr": lr_encoder},
        ]

    lr = getattr(cfg.training, "lr", None)
    if lr is None:
        raise ValueError("No learning rate found for frozen model. Set training.lr.")

    model = build_transformer(cfg, device)

    return model, [
        {"params": model.parameters(), "lr": lr},
    ]

def make_criterion(num_classes: int):
    if num_classes == 1:
        return nn.BCEWithLogitsLoss()
    if num_classes == 2:
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unsupported num_classes={num_classes}. Expected 1 or 2.")


def class_metrics(samples: list[dict]) -> dict:
    y_true = [s["y_true"] for s in samples]
    y_pred = [s["y_pred"] for s in samples]
    precision, recall, f1_per_class, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "precision_pain": float(precision[0]),
        "precision_disgust": float(precision[1]),
        "recall_pain": float(recall[0]),
        "recall_disgust": float(recall[1]),
        "f1_pain": float(f1_per_class[0]),
        "f1_disgust": float(f1_per_class[1]),
        "support_pain": int(support[0]),
        "support_disgust": int(support[1]),
    }


def write_summary_csv(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "fold", "best_val_f1", "train_model_test_f1", "loss", "accuracy", "f1_macro",
        "precision_pain", "precision_disgust", "recall_pain", "recall_disgust",
        "f1_pain", "f1_disgust", "support_pain", "support_disgust",
        "mean_pred_confidence", "mean_confidence_correct", "mean_confidence_wrong",
        "n_train_subjects", "n_val_subjects", "n_test_subjects",
        "n_train_videos", "n_val_videos", "n_test_videos", "best_model_path",
        "vae_trained_per_fold", "vae_model_name", "vae_checkpoint_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def aggregate_fold_rows(rows: list[dict]) -> dict:
    metrics = [
        "loss", "accuracy", "f1_macro", "precision_pain", "precision_disgust",
        "recall_pain", "recall_disgust", "f1_pain", "f1_disgust",
        "mean_pred_confidence", "mean_confidence_correct", "mean_confidence_wrong",
    ]

    aggregate = {"n_folds": len(rows)}
    for metric in metrics:
        values = [r[metric] for r in rows if r.get(metric) is not None]
        if values:
            aggregate[f"{metric}_mean"] = float(np.mean(values))
            aggregate[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    aggregate["confusion_matrix_sum"] = np.sum(
        [np.array(row["confusion_matrix"]) for row in rows], axis=0
    ).astype(int).tolist()
    return aggregate

def make_fold_sequence_root(cfg: SimpleNamespace, out_root: Path, fold_idx: int) -> Path:
    """
    Store fold-specific frozen feature sequences under data/feature_sequences,
    consistent with precompute_vae_features.py.
    """
    vae_name = getattr(cfg.vae, "model_name", "vae_model")
    feature_type = getattr(cfg.model, "feature_type", "mu").lower()
    run_name = f"model{cfg.logging.model_number}_{get_encoder_state(cfg)}"

    return (
        Path("data")
        / "feature_sequences"
        / "kfold"
        / run_name
        / f"fold_{fold_idx:02d}"
        / f"{vae_name}_{feature_type}"
    )


def samples_with_sequence_paths(samples: list[VideoSample], seq_root: Path, split: str) -> list[VideoSample]:
    out = []
    for sample in samples:
        out.append(
            VideoSample(
                video_id=sample.video_id,
                subject_id=sample.subject_id,
                y=sample.y,
                label=sample.label,
                frame_paths=None,
                sequence_path=str(seq_root / split / f"{sample.video_id}.pt"),
            )
        )
    return out


def count_selected_frames(samples: list[VideoSample]) -> int | None:
    total = 0
    found = False

    for sample in samples:
        if sample.frame_paths is not None:
            found = True
            total += len(sample.frame_paths)

    return total if found else None

def parse_args():
    parser = argparse.ArgumentParser(description="Person-wise stratified k-fold evaluation")
    parser.add_argument("--config", required=True, help="Path to model config YAML")
    parser.add_argument("--n_splits", type=int, default=10, help="Number of outer CV folds")
    parser.add_argument("--val_splits", type=int, default=10, help="Inner person-wise split size for validation")
    parser.add_argument("--seed", type=int, default=None, help="Override cfg.training.seed")
    parser.add_argument("--out_dir", type=str, default=None, help="Optional base output directory")
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Optional subset, e.g. --folds 0 1 2")
    parser.add_argument("--dry_run", action="store_true", help="Create and save splits without training")
    parser.add_argument("--train_vae_per_fold", action="store_true", help="Train a fold-specific VAE before hybrid training.",
)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ensure_xai_defaults(cfg)

    if args.seed is not None:
        cfg.training.seed = int(args.seed)

    base_seed = int(cfg.training.seed)
    seed_everything(base_seed)
    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")

    if args.train_vae_per_fold:
        samples = collect_frame_samples(cfg)
    else:
        samples = collect_samples(cfg)
    
    folds = make_outer_folds(samples, n_splits=args.n_splits, seed=base_seed)
    selected_folds = set(args.folds) if args.folds is not None else None

    out_root = make_kfold_output_root(cfg, args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    dataset_info = describe_samples(samples)
    dataset_info["encoder_state"] = get_encoder_state(cfg)
    dataset_info["feature_type"] = cfg.model.feature_type
    dataset_info["seed"] = base_seed
    save_json(dataset_info, out_root / "dataset_info.json")

    print("=== DATASET ===")
    print(json.dumps({k: v for k, v in dataset_info.items() if k != "subjects"}, indent=2, ensure_ascii=False))
    print(f"Output root: {out_root}")

    summary_rows: list[dict] = []

    for fold_idx, (train_val_idx, test_idx) in enumerate(folds):
        if selected_folds is not None and fold_idx not in selected_folds:
            continue

        train_val_samples = [samples[i] for i in train_val_idx]
        test_samples = [samples[i] for i in test_idx]
        train_samples, val_samples = split_train_val_personwise(
            train_val_samples,
            seed=base_seed,
            val_splits=args.val_splits,
        )

        fold_dir = out_root / f"fold_{fold_idx:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        split_info = {
            "fold": fold_idx,
            "seed": base_seed,
            "train": describe_samples(train_samples),
            "val": describe_samples(val_samples),
            "test": describe_samples(test_samples),
        }
        save_json(split_info, fold_dir / "split_info.json")

        print("\n" + "=" * 100)
        print(f"FOLD {fold_idx + 1}/{args.n_splits}")
        print(json.dumps({
            "seed": base_seed,
            "train": {k: v for k, v in split_info["train"].items() if k != "subjects"},
            "val": {k: v for k, v in split_info["val"].items() if k != "subjects"},
            "test": {k: v for k, v in split_info["test"].items() if k != "subjects"},
        }, indent=2, ensure_ascii=False))

        if args.dry_run:
            continue

        fold_cfg = copy.deepcopy(cfg)
        fold_cfg.training.seed = base_seed
        fold_cfg.logging.out_dir = str(out_root)
        fold_cfg.logging.model_number = f"{cfg.logging.model_number}_fold{fold_idx:02d}"

        n_train_frames = count_selected_frames(train_samples)
        n_val_frames = count_selected_frames(val_samples)
        n_test_frames = count_selected_frames(test_samples)

        seed_everything(base_seed)

        if args.train_vae_per_fold:
            fold_vae_ckpt = train_fold_vae(
                cfg=fold_cfg,
                train_samples=train_samples,
                val_samples=val_samples,
                fold_dir=fold_dir,
                device=device,
            )

            fold_cfg.vae.checkpoint_path = fold_vae_ckpt
            fold_cfg.vae.model_name = f"{cfg.vae.model_name}_fold{fold_idx:02d}"

            if not is_part_unfrozen(fold_cfg):
                seq_root = make_fold_sequence_root(
                    cfg=fold_cfg,
                    out_root=out_root,
                    fold_idx=fold_idx,
                )

                for split_name, split_samples in [
                    ("train", train_samples),
                    ("val", val_samples),
                    ("test", test_samples),
                ]:
                    precompute_samples(
                        samples=split_samples,
                        out_dir=str(seq_root / split_name),
                        ckpt_path=fold_cfg.vae.checkpoint_path,
                        feature_type=fold_cfg.model.feature_type,
                        device=fold_cfg.training.device,
                        img_size=fold_cfg.data.img_size,
                        batch_size=64,
                        num_workers=fold_cfg.data.num_workers,
                        l2_norm=False,
                        cfg=fold_cfg,
                    )

                train_samples = samples_with_sequence_paths(train_samples, seq_root, "train")
                val_samples = samples_with_sequence_paths(val_samples, seq_root, "val")
                test_samples = samples_with_sequence_paths(test_samples, seq_root, "test")
                fold_cfg.data.mu_root = str(seq_root)


        train_loader, val_loader, test_loader = make_fold_loaders(
            fold_cfg, train_samples, val_samples, test_samples
        )

        model, optimizer_groups = build_model_and_optimizer_groups(fold_cfg, device)


        train_result = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            optimizer_param_groups=optimizer_groups,
            device=device,
            cfg=fold_cfg,
        )

        checkpoint = torch.load(train_result["best_model_path"], map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        criterion = make_criterion(fold_cfg.model.num_classes)
        results = run_evaluation(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            encoder_state=get_encoder_state(fold_cfg),
            num_classes=fold_cfg.model.num_classes,
        )
        extra = class_metrics(results["samples"])

        metadata = {
            "fold": fold_idx,
            "seed": base_seed,
            "best_val_f1": train_result.get("best_val_f1"),
            "train_model_test_f1": train_result.get("test_f1"),
            "best_model_path": train_result.get("best_model_path"),
            "n_train_subjects": split_info["train"]["n_subjects"],
            "n_val_subjects": split_info["val"]["n_subjects"],
            "n_test_subjects": split_info["test"]["n_subjects"],
            "n_train_videos": split_info["train"]["n_videos"],
            "n_val_videos": split_info["val"]["n_videos"],
            "n_test_videos": split_info["test"]["n_videos"],
            "vae_checkpoint_path": getattr(fold_cfg.vae, "checkpoint_path", None),
            "vae_model_name": getattr(fold_cfg.vae, "model_name", None),
            "vae_trained_per_fold": bool(args.train_vae_per_fold),
            "n_train_frames": n_train_frames,
            "n_val_frames": n_val_frames,
            "n_test_frames": n_test_frames,
            **extra,
        }
        save_results_in_json(results, fold_dir, split_name="test", metadata=metadata)

        row = {
            **metadata,
            "loss": results["loss"],
            "accuracy": results["accuracy"],
            "f1_macro": results["f1_macro"],
            "confusion_matrix": results["confusion_matrix"],
            "mean_pred_confidence": results["mean_pred_confidence"],
            "mean_confidence_correct": results["mean_confidence_correct"],
            "mean_confidence_wrong": results["mean_confidence_wrong"],
        }
        summary_rows.append(row)
        save_json(row, fold_dir / "fold_summary.json")

        print(
            f"Fold {fold_idx}: f1_macro={row['f1_macro']:.4f}, "
            f"acc={row['accuracy']:.4f}, mean_conf={row['mean_pred_confidence']:.4f}"
        )

        del model, optimizer_groups, train_loader, val_loader, test_loader
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.dry_run:
        print("Dry run finished. Splits were saved, no training was started.")
        return

    write_summary_csv(summary_rows, out_root / "kfold_summary.csv")
    save_json(summary_rows, out_root / "kfold_summary.json")

    aggregate = aggregate_fold_rows(summary_rows)
    aggregate["seed"] = base_seed
    aggregate["config_path"] = str(Path(args.config).resolve())
    aggregate["base_config"] = namespace_to_dict(cfg)
    save_json(aggregate, out_root / "kfold_aggregate.json")

    print("\n=== K-FOLD AGGREGATE ===")
    print(json.dumps({k: v for k, v in aggregate.items() if k != "base_config"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
