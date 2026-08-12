#!/usr/bin/env python3
"""
Train  hybrid model on an AU-held-out person-wise split

Purpose
-------
Architecture/model selection can remain based on the completed person-wise K-fold
experiments. This script trains the selected architecture with a fixed
person-wise test set containing all AU-annotated subjects

Split:
- test      = all samples whose subject has AU timeline annotations
- train/val = all remaining subjects, split person-wise and stratified by label

This is intended for the final AU-based XAI plausibility evaluation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import re
from pathlib import Path

import pandas as pd
import torch

from src.hybrid.evaluation.evaluate_core import run_evaluation, save_results_in_json
from src.hybrid.cross_validation.kfold_data import (
    VideoSample,
    collect_samples,
    describe_samples,
    make_fold_loaders,
    split_train_val_personwise,
)
from src.hybrid.cross_validation.kfold_vae import train_fold_vae
from src.hybrid.cross_validation.kfold_utils import (
    ensure_xai_defaults,
    get_encoder_state,
    is_part_unfrozen,
    load_yaml_config,
    namespace_to_dict,
    save_json,
    seed_everything,
)
from src.hybrid.cross_validation.run_personwise_kfold import (
    build_model_and_optimizer_groups,
    class_metrics,
    make_criterion,
)


def extract_core_video_id(text: str) -> str | None:
    """
    Extract IDs like SUB000003_001 from:
    - SUB000003_001_frontal_druck_pain_none
    - MSE-Segmente Block 1 _ neu - SUB000003_001_timeline.csv
    """
    match = re.search(r"([A-Z]{3}\d{6}_\d{3})", str(text))
    return match.group(1) if match else None


def subject_from_video_id(video_id: str | None) -> str | None:
    return video_id.split("_")[0] if video_id else None


def collect_au_timelines(au_root: Path) -> dict[str, str]:
    au_files: dict[str, str] = {}

    for path in sorted(au_root.rglob("*timeline*.csv")):
        core_id = extract_core_video_id(path.name)
        if core_id:
            au_files[core_id] = str(path)

    if not au_files:
        raise RuntimeError(f"No AU timeline CSVs found below: {au_root}")

    return au_files


def split_au_heldout(
    samples: list[VideoSample],
    au_subjects: set[str],
) -> tuple[list[VideoSample], list[VideoSample]]:
    test_samples = [s for s in samples if s.subject_id in au_subjects]
    train_val_samples = [s for s in samples if s.subject_id not in au_subjects]

    if not test_samples:
        raise RuntimeError("No samples found for AU-held-out test subjects.")
    if not train_val_samples:
        raise RuntimeError("No train/val samples left after holding out AU subjects.")

    overlap = {s.subject_id for s in test_samples} & {s.subject_id for s in train_val_samples}
    if overlap:
        raise RuntimeError(f"Person-wise split violation. Subjects in both train/val and test: {sorted(overlap)}")

    return train_val_samples, test_samples


def write_sample_table(samples: list[VideoSample], split: str, au_files: dict[str, str], out_csv: Path) -> None:
    rows = []

    for sample in samples:
        core_id = extract_core_video_id(sample.video_id)
        rows.append({
            "split": split,
            "video_id": sample.video_id,
            "core_video_id": core_id,
            "subject_id": sample.subject_id,
            "label": sample.label,
            "y": sample.y,
            "has_au_timeline": core_id in au_files if core_id else False,
            "au_timeline_path": au_files.get(core_id, "") if core_id else "",
            "n_frames": len(sample.frame_paths) if sample.frame_paths is not None else None,
            "sequence_path": sample.sequence_path,
        })

    pd.DataFrame(rows).to_csv(out_csv, index=False)


def augment_test_predictions_with_au(fold_dir: Path, au_files: dict[str, str]) -> None:
    pred_path = fold_dir / "test_predictions.json"
    if not pred_path.exists():
        print(f"[WARN] test_predictions.json not found, cannot augment: {pred_path}")
        return

    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    rows = []
    for row in preds:
        row = dict(row)
        core_id = extract_core_video_id(row.get("video_id", ""))
        row["core_video_id"] = core_id
        row["has_au_timeline"] = core_id in au_files if core_id else False
        row["au_timeline_path"] = au_files.get(core_id, "") if core_id else ""
        rows.append(row)

    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    pd.DataFrame(rows).to_csv(fold_dir / "test_predictions_with_au.csv", index=False)


def write_summary_csv(row: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train model43-style AU-held-out split.")
    parser.add_argument("--config", required=True, help="Path to model config YAML.")
    parser.add_argument("--au_root", required=True, help="Root containing AU timeline CSV files.")
    parser.add_argument("--out_dir", required=True, help="Output directory for this AU-held-out run.")
    parser.add_argument("--seed", type=int, default=None, help="Override cfg.training.seed.")
    parser.add_argument("--val_splits", type=int, default=10, help="Person-wise validation split denominator.")
    parser.add_argument("--train_vae", action="store_true", help="Train a leakage-free VAE on train/val samples.")
    parser.add_argument("--dry_run", action="store_true", help="Only create and save split files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = load_yaml_config(args.config)
    ensure_xai_defaults(cfg)

    if args.seed is not None:
        cfg.training.seed = int(args.seed)

    seed = int(cfg.training.seed)
    seed_everything(seed)

    if not is_part_unfrozen(cfg):
        raise ValueError(
            "This AU-held-out script is currently intended for part_unfr/partially_unfrozen models."
        )

    device = torch.device(cfg.training.device if torch.cuda.is_available() else "cpu")
    au_root = Path(args.au_root).expanduser().resolve()
    out_root = Path(args.out_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    au_files = collect_au_timelines(au_root)
    au_subjects = {subject_from_video_id(core_id) for core_id in au_files}
    au_subjects = {s for s in au_subjects if s}

    samples = collect_samples(cfg)
    train_val_samples, test_samples = split_au_heldout(samples, au_subjects)
    train_samples, val_samples = split_train_val_personwise(
        train_val_samples=train_val_samples,
        seed=seed,
        val_splits=args.val_splits,
    )

    split_info = {
        "split_type": "au_heldout_personwise",
        "seed": seed,
        "val_splits": args.val_splits,
        "au_root": str(au_root),
        "n_au_timeline_files": len(au_files),
        "n_au_subjects_in_annotation_folder": len(au_subjects),
        "train": describe_samples(train_samples),
        "val": describe_samples(val_samples),
        "test": describe_samples(test_samples),
    }
    save_json(split_info, out_root / "split_info.json")
    save_json(namespace_to_dict(cfg), out_root / "base_config.json")

    write_sample_table(train_samples, "train", au_files, out_root / "train_samples.csv")
    write_sample_table(val_samples, "val", au_files, out_root / "val_samples.csv")
    write_sample_table(test_samples, "test", au_files, out_root / "test_samples.csv")

    print("=== AU-HELD-OUT SPLIT ===")
    print(json.dumps({k: v for k, v in split_info.items() if k not in {"train", "val", "test"}}, indent=2))
    print("train:", {k: v for k, v in split_info["train"].items() if k != "subjects"})
    print("val:  ", {k: v for k, v in split_info["val"].items() if k != "subjects"})
    print("test: ", {k: v for k, v in split_info["test"].items() if k != "subjects"})
    print("Output:", out_root)

    if args.dry_run:
        print("[DRY RUN] Split files saved. No training started.")
        return

    run_cfg = copy.deepcopy(cfg)
    run_cfg.training.seed = seed
    run_cfg.logging.out_dir = str(out_root)
    run_cfg.logging.model_number = f"{cfg.logging.model_number}_auheldout"

    if args.train_vae:
        print("\n=== TRAINING AU-HELD-OUT VAE ===")
        vae_ckpt = train_fold_vae(
            cfg=run_cfg,
            train_samples=train_samples,
            val_samples=val_samples,
            fold_dir=out_root,
            device=device,
        )
        run_cfg.vae.checkpoint_path = vae_ckpt
        run_cfg.vae.model_name = f"{getattr(cfg.vae, 'model_name', 'vae_model')}_auheldout"
    else:
        print("[WARN] Using existing VAE checkpoint from config. This may include AU-test subjects if it was trained globally.")

    train_loader, val_loader, test_loader = make_fold_loaders(
        run_cfg,
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
    )

    model, optimizer_groups = build_model_and_optimizer_groups(run_cfg, device)

    from src.hybrid.train.baseline_train import train_model

    train_result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        optimizer_param_groups=optimizer_groups,
        device=device,
        cfg=run_cfg,
    )

    checkpoint = torch.load(train_result["best_model_path"], map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = make_criterion(run_cfg.model.num_classes)
    results = run_evaluation(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        encoder_state=get_encoder_state(run_cfg),
        num_classes=run_cfg.model.num_classes,
    )
    extra = class_metrics(results["samples"])

    metadata = {
        "split_type": "au_heldout_personwise",
        "seed": seed,
        "val_splits": args.val_splits,
        "best_val_f1": train_result.get("best_val_f1"),
        "train_model_test_f1": train_result.get("test_f1"),
        "best_model_path": train_result.get("best_model_path"),
        "vae_checkpoint_path": getattr(run_cfg.vae, "checkpoint_path", None),
        "vae_model_name": getattr(run_cfg.vae, "model_name", None),
        "vae_trained_for_au_split": bool(args.train_vae),
        "n_train_subjects": split_info["train"]["n_subjects"],
        "n_val_subjects": split_info["val"]["n_subjects"],
        "n_test_subjects": split_info["test"]["n_subjects"],
        "n_train_videos": split_info["train"]["n_videos"],
        "n_val_videos": split_info["val"]["n_videos"],
        "n_test_videos": split_info["test"]["n_videos"],
        **extra,
    }

    save_results_in_json(results, out_root, split_name="test", metadata=metadata)
    augment_test_predictions_with_au(out_root, au_files)

    summary = {
        **metadata,
        "loss": results["loss"],
        "accuracy": results["accuracy"],
        "f1_macro": results["f1_macro"],
        "confusion_matrix": results["confusion_matrix"],
        "mean_pred_confidence": results["mean_pred_confidence"],
        "mean_confidence_correct": results["mean_confidence_correct"],
        "mean_confidence_wrong": results["mean_confidence_wrong"],
    }
    save_json(summary, out_root / "au_heldout_summary.json")
    write_summary_csv(summary, out_root / "au_heldout_summary.csv")

    print("\n=== AU-HELD-OUT TEST RESULT ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
