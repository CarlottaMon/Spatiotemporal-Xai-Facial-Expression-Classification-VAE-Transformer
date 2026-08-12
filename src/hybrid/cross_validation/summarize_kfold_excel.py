#!/usr/bin/env python3
"""
Create one Excel file that compares completed person-wise k-fold runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


METRICS = [
    "f1_macro", "accuracy", "loss",
    "precision_pain", "precision_disgust",
    "recall_pain", "recall_disgust",
    "f1_pain", "f1_disgust",
    "mean_pred_confidence", "mean_confidence_correct", "mean_confidence_wrong",
]

FOLD_COLUMNS_FIRST = [
    "model", "fold", "f1_macro", "accuracy", "loss",
    "precision_pain", "precision_disgust", "recall_pain", "recall_disgust",
    "f1_pain", "f1_disgust", "support_pain", "support_disgust",
    "mean_pred_confidence", "mean_confidence_correct", "mean_confidence_wrong",
    "n_train_subjects", "n_val_subjects", "n_test_subjects",
    "n_train_videos", "n_val_videos", "n_test_videos",
    "pain_correct", "pain_as_disgust", "disgust_as_pain", "disgust_correct",
    "best_model_path", "kfold_root",
]

PRED_COLUMNS_FIRST = [
    "model", "fold", "video_id", "subject_id",
    "y_true", "y_true_name", "y_pred", "y_pred_name", "correct",
    "prob_pain", "prob_disgust", "pred_confidence", "confidence_margin",
    "kfold_root",
]


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_kfold_roots(paths: list[str]) -> list[Path]:
    """Accept k-fold roots or parent directories and return unique k-fold roots."""
    roots: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if (path / "kfold_summary.json").exists():
            candidates = [path]
        elif path.is_dir():
            candidates = sorted(p.parent for p in path.rglob("kfold_summary.json"))
        else:
            raise FileNotFoundError(path)

        for root in candidates:
            if root not in seen:
                roots.append(root)
                seen.add(root)

    if not roots:
        raise RuntimeError("No k-fold roots found.")
    return roots


def model_name(root: Path) -> str:
    """Prefer model name from saved config; fall back to folder name."""
    agg_path = root / "kfold_aggregate.json"
    if not agg_path.exists():
        return root.name

    cfg = read_json(agg_path).get("base_config", {})
    model_number = cfg.get("logging", {}).get("model_number")
    encoder_state = cfg.get("experiment", {}).get("encoder_state")
    return f"model{model_number}_{encoder_state}" if model_number and encoder_state else root.name


def flatten_confusion_matrix(row: dict[str, Any]) -> dict[str, Any]:
    cm = row.get("confusion_matrix")
    if isinstance(cm, list) and len(cm) == 2 and all(isinstance(r, list) and len(r) == 2 for r in cm):
        row.update({
            "pain_correct": cm[0][0],
            "pain_as_disgust": cm[0][1],
            "disgust_as_pain": cm[1][0],
            "disgust_correct": cm[1][1],
        })
    return row


def load_fold_table(root: Path) -> pd.DataFrame:
    rows = []
    name = model_name(root)
    for row in read_json(root / "kfold_summary.json"):
        row = flatten_confusion_matrix(dict(row))
        row.update({"model": name, "kfold_root": str(root)})
        rows.append(row)
    return pd.DataFrame(rows)


def load_prediction_table(root: Path) -> pd.DataFrame:
    rows = []
    name = model_name(root)

    for path in sorted(root.glob("fold_*/test_predictions.json")):
        fold = int(path.parent.name.split("_")[-1])
        for row in read_json(path):
            row = dict(row)
            row.update({"model": name, "fold": fold, "kfold_root": str(root)})
            rows.append(row)

    return pd.DataFrame(rows)


def order_columns(df: pd.DataFrame, first_cols: list[str]) -> pd.DataFrame:
    first = [c for c in first_cols if c in df.columns]
    rest = [c for c in df.columns if c not in first]
    return df[first + rest]


def make_model_summary(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, group in folds.groupby("model", sort=True):
        row: dict[str, Any] = {"model": name, "n_folds": group["fold"].nunique()}

        for metric in METRICS:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=1)
            row[f"{metric}_median"] = values.median()
            row[f"{metric}_min"] = values.min()
            row[f"{metric}_max"] = values.max()

        f1 = pd.to_numeric(group["f1_macro"], errors="coerce")
        row["best_fold"] = int(group.loc[f1.idxmax(), "fold"])
        row["worst_fold"] = int(group.loc[f1.idxmin(), "fold"])
        row["fold_closest_to_mean_f1"] = int(group.loc[(f1 - f1.mean()).abs().idxmin(), "fold"])

        for col in ["pain_correct", "pain_as_disgust", "disgust_as_pain", "disgust_correct"]:
            if col in group.columns:
                row[f"{col}_sum"] = pd.to_numeric(group[col], errors="coerce").sum()

        rows.append(row)

    return pd.DataFrame(rows).sort_values("f1_macro_mean", ascending=False)


def make_xai_candidates(preds: pd.DataFrame, top_n: int) -> pd.DataFrame:
    if preds.empty or not {"model", "correct", "pred_confidence"}.issubset(preds.columns):
        return pd.DataFrame()

    rows = []
    for name, group in preds.groupby("model", sort=True):
        correct = group[group["correct"] == True]   # noqa: E712
        wrong = group[group["correct"] == False]    # noqa: E712
        selections = {
            "correct_high_confidence": correct.sort_values("pred_confidence", ascending=False).head(top_n),
            "correct_low_confidence": correct.sort_values("pred_confidence", ascending=True).head(top_n),
            "wrong_high_confidence": wrong.sort_values("pred_confidence", ascending=False).head(top_n),
            "wrong_low_confidence": wrong.sort_values("pred_confidence", ascending=True).head(top_n),
        }
        for category, selected in selections.items():
            for _, row in selected.iterrows():
                out = row.to_dict()
                out["xai_category"] = category
                rows.append(out)

    return order_columns(pd.DataFrame(rows), ["xai_category"] + PRED_COLUMNS_FIRST) if rows else pd.DataFrame()


def write_excel(folds: pd.DataFrame, preds: pd.DataFrame, roots: list[Path], out: Path, top_n: int) -> None:
    readme = pd.DataFrame([
        ["Purpose", "Comparison of person-wise k-fold results across models."],
        ["Input roots", " ; ".join(str(r) for r in roots)],
        ["model_summary", "One row per model; mean/std/median/min/max over folds."],
        ["fold_metrics", "One row per model and fold."],
        ["predictions_all", "All fold test predictions, if available."],
        ["xai_candidates", "Correct/wrong and high/low confidence candidates for XAI."],
        ["confusion_matrix", "Rows=true [pain, disgust], columns=predicted [pain, disgust]."],
    ], columns=["Item", "Value"])

    folds = order_columns(folds.sort_values(["model", "fold"]), FOLD_COLUMNS_FIRST)
    preds = order_columns(preds.sort_values(["model", "fold", "video_id"]), PRED_COLUMNS_FIRST) if not preds.empty else preds

    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out) as writer:
        readme.to_excel(writer, "README", index=False)
        make_model_summary(folds).to_excel(writer, "model_summary", index=False)
        folds.to_excel(writer, "fold_metrics", index=False)
        if not preds.empty:
            preds.to_excel(writer, "predictions_all", index=False)
        candidates = make_xai_candidates(preds, top_n)
        if not candidates.empty:
            candidates.to_excel(writer, "xai_candidates", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kfold_roots", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--xai_top_n", type=int, default=20)
    args = parser.parse_args()

    roots = find_kfold_roots(args.kfold_roots)
    folds = pd.concat([load_fold_table(root) for root in roots], ignore_index=True)
    preds = pd.concat([load_prediction_table(root) for root in roots], ignore_index=True)

    write_excel(folds, preds, roots, Path(args.out), args.xai_top_n)

    print(f"K-fold roots: {len(roots)}")
    print(f"Fold rows: {len(folds)}")
    print(f"Prediction rows: {len(preds)}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
