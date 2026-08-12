"""
Collect and summarize evaluation results from trained model runs

Workflow:
- Scan an experiment directory for model configuration files
- Load the corresponding test evaluation metrics
- Extract model architecture, training, VAE, and checkpoint metadata
- Include Macro-F1, accuracy, loss, confidence measures, and confusion-matrix counts
- Rank available runs by test Macro-F1
- Save all collected results to one Excel workbook

This script summarizes existing evaluation outputs and does not run model
inference itself
"""

import json
from pathlib import Path
import argparse

import yaml
from openpyxl import Workbook


def find_model_runs(root_dir):
    root = Path(root_dir)
    return sorted([p for p in root.rglob("*_config.yaml")])


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_cfg_base(cfg):
    if "config" in cfg and isinstance(cfg["config"], dict):
        return cfg["config"]
    return cfg


def build_model_id(cfg_base):
    logging_cfg = cfg_base.get("logging", {})
    experiment_cfg = cfg_base.get("experiment", {})

    model_number = logging_cfg.get("model_number", None)
    encoder_state = experiment_cfg.get("encoder_state", None)

    if model_number is None or encoder_state is None:
        return None

    return f"model{model_number}_{encoder_state}"


def get_checkpoint_and_run_name(config_dir):
    checkpoint_candidates = sorted(config_dir.glob("*_best_model.pt"))

    if len(checkpoint_candidates) == 1:
        checkpoint_path = checkpoint_candidates[0]
        run_name = checkpoint_path.stem.replace("_best_model", "")
    else:
        checkpoint_path = None
        run_name = config_dir.name

    return checkpoint_path, run_name


def get_cm_value(metrics, row_idx, col_idx):
    cm = metrics.get("confusion_matrix", None)

    if cm is None:
        return None

    try:
        return cm[row_idx][col_idx]
    except Exception:
        return None


def get_model_row(cfg_path):
    cfg = load_yaml(cfg_path)
    cfg_base = get_cfg_base(cfg)
    run_info = cfg.get("run_info", {})

    config_dir = Path(cfg_path).parent
    eval_dir = config_dir / "evaluation"
    metrics_path = eval_dir / "test_metrics.json"

    if not metrics_path.exists():
        return None

    metrics = load_json(metrics_path)

    checkpoint_path, run_name = get_checkpoint_and_run_name(config_dir)

    experiment_cfg = cfg_base.get("experiment", {})
    model_cfg = cfg_base.get("model", {})
    vae_cfg = cfg_base.get("vae", {})
    data_cfg = cfg_base.get("data", {})
    training_cfg = cfg_base.get("training", {})
    logging_cfg = cfg_base.get("logging", {})

    model_id = build_model_id(cfg_base)

    row = {
        "model_id": model_id,
        "run_name": run_name,
        "model_name": run_name,
        "vae_base": vae_cfg.get("model_name", None),
        "feature_type": model_cfg.get("feature_type", "mu"),
        "frames_per_video": data_cfg.get("frames_per_video", None),
        "mu_root": data_cfg.get("mu_root", None),
        "encoder_state": experiment_cfg.get("encoder_state", None),
        "unfrozen_layers": experiment_cfg.get("unfrozen_layers", None),
        "pooling": model_cfg.get("pooling", None),
        "head_layers": model_cfg.get("head_layers", None),
        "transformer_num_layers": model_cfg.get("num_layers", None),
        "transformer_nhead": model_cfg.get("nhead", None),
        "num_classes": model_cfg.get("num_classes", None),
        "test_f1_macro": metrics.get("f1_macro", None),
        "best_val_f1_macro": run_info.get("best_val_f1", None),
        "best_epoch": run_info.get("best_epoch", None),
        "stopped_epoch": run_info.get("stopped_epoch", None),
        "test_loss": metrics.get("loss", None),
        "test_accuracy": metrics.get("accuracy", None),
        "prediction_confidence": metrics.get("mean_pred_confidence", None),
        "confidence_correct": metrics.get("mean_confidence_correct", None),
        "confidence_wrong": metrics.get("mean_confidence_wrong", None),
        "true_pain_pred_pain": get_cm_value(metrics, 0, 0),
        "true_pain_pred_disgust": get_cm_value(metrics, 0, 1),
        "true_disgust_pred_pain": get_cm_value(metrics, 1, 0),
        "true_disgust_pred_disgust": get_cm_value(metrics, 1, 1),
        "seed": training_cfg.get("seed", None),
        "model_number": logging_cfg.get("model_number", None),
        "config_path": str(cfg_path),
        "metrics_path": str(metrics_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else "",
    }

    return row


def save_to_excel(rows, out_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "evaluation_results"

    headers = [
        "rank",
        "model_id",
        "run_name",
        "model_name",
        "vae_base",
        "feature_type",
        "frames_per_video",
        "mu_root",
        "encoder_state",
        "unfrozen_layers",
        "pooling",
        "head_layers",
        "transformer_num_layers",
        "transformer_nhead",
        "num_classes",
        "test_f1_macro",
        "best_val_f1_macro",
        "best_epoch",
        "stopped_epoch",
        "test_loss",
        "test_accuracy",
        "prediction_confidence",
        "confidence_correct",
        "confidence_wrong",
        "true_pain_pred_pain",
        "true_pain_pred_disgust",
        "true_disgust_pred_pain",
        "true_disgust_pred_disgust",
        "seed",
        "model_number",
        "config_path",
        "metrics_path",
        "checkpoint_path",
    ]

    ws.append(headers)

    for i, row in enumerate(rows, start=1):
        row["rank"] = i
        ws.append([row.get(h) for h in headers])

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter

        for cell in col:
            value = "" if cell.value is None else str(cell.value)
            max_len = max(max_len, len(value))

        ws.column_dimensions[col_letter].width = min(max_len + 2, 80)

    wb.save(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--out_path", type=str, required=True)
    args = parser.parse_args()

    rows = []

    for cfg_path in find_model_runs(args.root_dir):
        row = get_model_row(cfg_path)
        if row is not None:
            rows.append(row)

    rows.sort(
        key=lambda x: (
            x["test_f1_macro"] is not None,
            x["test_f1_macro"] if x["test_f1_macro"] is not None else -1,
        ),
        reverse=True,
    )

    save_to_excel(rows, args.out_path)
    print(f"Saved Excel summary to: {args.out_path}")


if __name__ == "__main__":
    main()