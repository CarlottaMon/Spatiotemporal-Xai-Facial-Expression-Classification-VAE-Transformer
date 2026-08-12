#!/usr/bin/env python3
"""
Aggregate IG-AU temporal plausibility outputs into one Excel workbook.

Expected input:
- Recursively searches for *_ig_au_summary.json
- For each summary, tries to read the matching *_ig_au_results.xlsx

Output workbook sheets:
- README
- video_summary
- testset_summary
- actual_label_summary
- predicted_label_summary
- target_label_summary
- prediction_correct_summary
- option_a
- option_b_per_au
- per_au_summary
- low_support_aus
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_option_a(video_id: str, metadata: dict, option_a: dict, au43: dict) -> dict:
    actual_label = metadata.get("actual_label") or metadata.get("label_normalized")
    row = {
        "video_id": video_id,
        "actual_label": actual_label,
        "predicted_label": metadata.get("predicted_label"),
        "target_label": metadata.get("target_label"),
        "prediction_correct": metadata.get("prediction_correct"),
        "target_is_actual": metadata.get("target_is_actual"),
        "target_is_predicted": metadata.get("target_is_predicted"),
        "au_mode": metadata.get("au_mode_resolved"),
        "selected_aus": ", ".join(metadata.get("selected_aus", [])),
        "topk": metadata.get("topk"),
        "A1_rho_au_sum_vs_ig": option_a.get("A1_spearman_rho_au_sum_vs_ig"),
        "A1_p_au_sum_vs_ig": option_a.get("A1_spearman_p_value_au_sum_vs_ig"),
        "A1_skipped_reason": option_a.get("A1_skipped_reason"),
        "A1_n_frames_with_any_selected_au": option_a.get("A1_n_frames_with_any_selected_au"),
        "A1_mean_ig_inside_window": option_a.get("A1_mean_ig_inside_window"),
        "A1_mean_ig_outside_window": option_a.get("A1_mean_ig_outside_window"),
        "A1_mean_au_sum_inside_window": option_a.get("A1_mean_au_sum_inside_window"),
        "A1_mean_au_sum_outside_window": option_a.get("A1_mean_au_sum_outside_window"),
        "AU43_available": au43.get("available"),
        "AU43_longest_active_run_s": au43.get("longest_active_run_s"),
        "AU43_has_run_at_least_min_duration": au43.get("has_run_at_least_min_duration"),
    }

    for key in ["A2_topk_overlap_ig_vs_au_sum", "A2_topk_overlap_ig_vs_au_max"]:
        data = option_a.get(key, {}) or {}
        row[f"{key}_n_overlap"] = data.get("n_overlap")
        row[f"{key}_overlap_ratio"] = data.get("overlap_ratio")
        row[f"{key}_n_positive_au_frames"] = data.get("n_positive_au_frames")
        row[f"{key}_effective_k_au"] = data.get("effective_k_au")
        row[f"{key}_skipped_reason"] = data.get("skipped_reason")
        row[f"{key}_top_ig"] = json.dumps(data.get("top_ig_frame_positions", []))
        row[f"{key}_top_au"] = json.dumps(data.get("top_au_frame_positions", []))
        row[f"{key}_overlap"] = json.dumps(data.get("overlap_frame_positions", []))
    return row


def find_matching_excel(summary_path: Path, summary: dict) -> Path | None:
    outputs = summary.get("outputs", {})
    if isinstance(outputs, dict) and outputs.get("excel"):
        path = Path(outputs["excel"])
        if path.exists():
            return path

    video_id = summary.get("metadata", {}).get("video_id")
    if video_id:
        candidate = summary_path.with_name(f"{video_id}_ig_au_results.xlsx")
        if candidate.exists():
            return candidate
    return None


def collect(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summaries = sorted(root.rglob("*_ig_au_summary.json"))
    option_a_rows = []
    per_au_rows = []

    for summary_path in summaries:
        summary = read_json(summary_path)
        metadata = summary.get("metadata", {})
        video_id = metadata.get("video_id", summary_path.name.replace("_ig_au_summary.json", ""))

        option_a_rows.append(
            flatten_option_a(
                video_id=video_id,
                metadata=metadata,
                option_a=summary.get("option_a", {}),
                au43=summary.get("au43_eye_closure_duration_check", {}),
            )
        )

        excel_path = find_matching_excel(summary_path, summary)
        if excel_path is None:
            continue

        try:
            per_au = pd.read_excel(excel_path, sheet_name="option_b_per_au")
        except Exception:
            continue

        per_au.insert(0, "summary_json", str(summary_path))
        per_au.insert(0, "video_id", video_id)
        actual_label = metadata.get("actual_label") or metadata.get("label_normalized")
        predicted_label = metadata.get("predicted_label")
        target_label = metadata.get("target_label")
        prediction_correct = metadata.get("prediction_correct")
        per_au.insert(1, "actual_label", actual_label)
        per_au.insert(2, "predicted_label", predicted_label)
        per_au.insert(3, "target_label", target_label)
        per_au.insert(4, "prediction_correct", prediction_correct)
        per_au.insert(5, "au_mode", metadata.get("au_mode_resolved"))
        per_au_rows.append(per_au)

    option_a_df = pd.DataFrame(option_a_rows)
    per_au_df = pd.concat(per_au_rows, ignore_index=True) if per_au_rows else pd.DataFrame()
    low_support_df = (
        per_au_df[per_au_df["low_support"]].copy()
        if not per_au_df.empty and "low_support" in per_au_df.columns
        else pd.DataFrame()
    )
    return option_a_df, per_au_df, low_support_df


def summarize_numeric_column(
    df: pd.DataFrame,
    source_sheet: str,
    metric: str,
    group_name: str = "all",
    group_value: str = "all",
    positive_meaning: str | None = None,
) -> dict[str, Any] | None:
    if df.empty or metric not in df.columns:
        return None

    values = pd.to_numeric(df[metric], errors="coerce").dropna()
    if values.empty:
        return None

    row: dict[str, Any] = {
        "source_sheet": source_sheet,
        "group_name": group_name,
        "group_value": group_value,
        "metric": metric,
        "n": int(values.shape[0]),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.shape[0] > 1 else 0.0,
        "median": float(values.median()),
        "min": float(values.min()),
        "max": float(values.max()),
        "n_positive": None,
        "percent_positive": None,
        "positive_meaning": positive_meaning,
    }

    if positive_meaning is not None:
        n_positive = int((values > 0).sum())
        row["n_positive"] = n_positive
        row["percent_positive"] = float(n_positive / values.shape[0] * 100.0)

    return row


def summarize_bool_column(
    df: pd.DataFrame,
    source_sheet: str,
    metric: str,
    group_name: str = "all",
    group_value: str = "all",
    positive_meaning: str | None = None,
) -> dict[str, Any] | None:
    if df.empty or metric not in df.columns:
        return None

    values = df[metric].dropna()
    if values.empty:
        return None

    bool_values = values.astype(bool)
    n_true = int(bool_values.sum())
    n = int(bool_values.shape[0])

    return {
        "source_sheet": source_sheet,
        "group_name": group_name,
        "group_value": group_value,
        "metric": metric,
        "n": n,
        "mean": float(bool_values.mean()),
        "std": None,
        "median": None,
        "min": None,
        "max": None,
        "n_positive": n_true,
        "percent_positive": float(n_true / n * 100.0) if n else None,
        "positive_meaning": positive_meaning or "positive = True",
    }


def build_option_a_summary(option_a: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    metrics = [
        (
            "A1_rho_au_sum_vs_ig",
            "positive = higher selected AU activity tends to coincide with higher IG attribution",
        ),
        (
            "A2_topk_overlap_ig_vs_au_sum_overlap_ratio",
            "positive = at least one top-k overlap between IG frames and AU-sum frames",
        ),
        (
            "A2_topk_overlap_ig_vs_au_max_overlap_ratio",
            "positive = at least one top-k overlap between IG frames and AU-max frames",
        ),
        ("A1_n_frames_with_any_selected_au", None),
        ("A1_mean_ig_inside_window", None),
        ("A1_mean_ig_outside_window", None),
        ("A1_mean_au_sum_inside_window", None),
        ("A1_mean_au_sum_outside_window", None),
        ("AU43_longest_active_run_s", None),
    ]

    rows: list[dict[str, Any]] = []

    if option_a.empty:
        return pd.DataFrame()

    if group_col is None or group_col not in option_a.columns:
        groups = [("all", "all", option_a)]
    else:
        groups = [
            (group_col, str(group_value), group_df)
            for group_value, group_df in option_a.groupby(group_col, dropna=False)
        ]

    for group_name, group_value, group_df in groups:
        for metric, positive_meaning in metrics:
            row = summarize_numeric_column(
                group_df,
                source_sheet="option_a",
                metric=metric,
                group_name=group_name,
                group_value=group_value,
                positive_meaning=positive_meaning,
            )
            if row is not None:
                rows.append(row)

        row = summarize_bool_column(
            group_df,
            source_sheet="option_a",
            metric="AU43_has_run_at_least_min_duration",
            group_name=group_name,
            group_value=group_value,
            positive_meaning="positive = AU43 eye closure lasted at least the configured minimum duration",
        )
        if row is not None:
            rows.append(row)

    return pd.DataFrame(rows)


def build_per_au_summary(per_au: pd.DataFrame) -> pd.DataFrame:
    if per_au.empty or "au" not in per_au.columns:
        return pd.DataFrame()

    group_cols = [c for c in ["target_label", "au", "au_group"] if c in per_au.columns]
    if "target_label" not in group_cols:
        group_cols = [c for c in ["actual_label", "au", "au_group"] if c in per_au.columns]
    if "target_label" not in group_cols and "actual_label" not in group_cols:
        group_cols = [c for c in ["au", "au_group"] if c in per_au.columns]

    rows: list[dict[str, Any]] = []

    for group_values, group_df in per_au.groupby(group_cols, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)

        base = {col: value for col, value in zip(group_cols, group_values)}
        n_rows = int(len(group_df))

        row: dict[str, Any] = {
            **base,
            "n_rows": n_rows,
        }

        if "active" in group_df.columns:
            active = group_df["active"].dropna().astype(bool)
            row["n_active_true"] = int(active.sum()) if not active.empty else None
            row["percent_active_true"] = float(active.mean() * 100.0) if not active.empty else None

        if "low_support" in group_df.columns:
            low = group_df["low_support"].dropna().astype(bool)
            row["n_low_support_true"] = int(low.sum()) if not low.empty else None
            row["percent_low_support_true"] = float(low.mean() * 100.0) if not low.empty else None

        for metric in ["rho", "active_ratio", "n_active_frames", "max_intensity", "mean_intensity", "std_intensity"]:
            if metric not in group_df.columns:
                continue

            values = pd.to_numeric(group_df[metric], errors="coerce").dropna()
            if values.empty:
                row[f"{metric}_n"] = 0
                row[f"{metric}_mean"] = None
                row[f"{metric}_median"] = None
                row[f"{metric}_std"] = None
                row[f"{metric}_min"] = None
                row[f"{metric}_max"] = None
                if metric == "rho":
                    row["rho_n_positive"] = None
                    row["rho_percent_positive"] = None
                continue

            row[f"{metric}_n"] = int(values.shape[0])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_median"] = float(values.median())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.shape[0] > 1 else 0.0
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())

            if metric == "rho":
                n_pos = int((values > 0).sum())
                row["rho_n_positive"] = n_pos
                row["rho_percent_positive"] = float(n_pos / values.shape[0] * 100.0)

        rows.append(row)

    return pd.DataFrame(rows)


def write_excel(out: Path, option_a: pd.DataFrame, per_au: pd.DataFrame, low_support: pd.DataFrame, root: Path) -> None:
    readme = pd.DataFrame([
        ["Purpose", "Aggregated IG-AU temporal plausibility results."],
        ["Input root", str(root)],
        ["video_summary", "One row per video; compact per-video temporal AU plausibility summary."],
        ["testset_summary", "Aggregated descriptive statistics across all evaluated AU videos."],
        ["actual_label_summary", "Same statistics grouped by actual_label / ground truth."],
        ["predicted_label_summary", "Same statistics grouped by predicted_label."],
        ["target_label_summary", "Same statistics grouped by explained target_label. If target_class=pred, this should match predicted_label."],
        ["prediction_correct_summary", "Same statistics grouped by prediction_correct."],
        ["option_a", "Option A1 AU-sum correlation and Option A2 top-k overlap per video."],
        ["option_b_per_au", "One row per video and AU; includes active_ratio and low_support flag."],
        ["per_au_summary", "Aggregated per-AU statistics, grouped by target_label and AU when available."],
        ["low_support_aus", "Subset of option_b_per_au where active_ratio is below threshold."],
        ["Interpretation note", "Positive rho means that higher AU intensity tends to coincide with higher IG attribution. Top-k overlap ratios describe how many of the top IG frames also belong to the top AU frames."],
    ], columns=["Item", "Description"])

    if option_a.empty:
        video_summary = pd.DataFrame()
    else:
        cols = [
            "video_id", "actual_label", "predicted_label", "target_label",
            "prediction_correct", "target_is_actual", "target_is_predicted",
            "au_mode", "selected_aus", "A1_rho_au_sum_vs_ig",
            "A2_topk_overlap_ig_vs_au_sum_overlap_ratio",
            "A2_topk_overlap_ig_vs_au_sum_n_positive_au_frames",
            "A2_topk_overlap_ig_vs_au_sum_skipped_reason",
            "A2_topk_overlap_ig_vs_au_max_overlap_ratio",
            "A2_topk_overlap_ig_vs_au_max_n_positive_au_frames",
            "A2_topk_overlap_ig_vs_au_max_skipped_reason",
            "A1_mean_ig_inside_window", "A1_mean_ig_outside_window",
            "A1_n_frames_with_any_selected_au",
            "AU43_longest_active_run_s", "AU43_has_run_at_least_min_duration",
        ]
        video_summary = option_a[[c for c in cols if c in option_a.columns]].copy()

    testset_summary = build_option_a_summary(option_a, group_col=None)
    actual_label_summary = build_option_a_summary(option_a, group_col="actual_label")
    predicted_label_summary = build_option_a_summary(option_a, group_col="predicted_label")
    target_label_summary = build_option_a_summary(option_a, group_col="target_label")
    prediction_correct_summary = build_option_a_summary(option_a, group_col="prediction_correct")
    per_au_summary = build_per_au_summary(per_au)


    out.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out) as writer:
        readme.to_excel(writer, "README", index=False)
        video_summary.to_excel(writer, "video_summary", index=False)
        testset_summary.to_excel(writer, "testset_summary", index=False)
        actual_label_summary.to_excel(writer, "actual_label_summary", index=False)
        predicted_label_summary.to_excel(writer, "predicted_label_summary", index=False)
        target_label_summary.to_excel(writer, "target_label_summary", index=False)
        prediction_correct_summary.to_excel(writer, "prediction_correct_summary", index=False)
        option_a.to_excel(writer, "option_a", index=False)
        if not per_au.empty:
            per_au.to_excel(writer, "option_b_per_au", index=False)
        if not per_au_summary.empty:
            per_au_summary.to_excel(writer, "per_au_summary", index=False)
        if not low_support.empty:
            low_support.to_excel(writer, "low_support_aus", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize IG-AU evaluation outputs.")
    parser.add_argument("--root", required=True, help="Root directory containing per-video IG-AU outputs.")
    parser.add_argument("--out", required=True, help="Output .xlsx path.")
    args = parser.parse_args()

    root = Path(args.root).expanduser().resolve()
    option_a, per_au, low_support = collect(root)
    write_excel(Path(args.out).expanduser().resolve(), option_a, per_au, low_support, root)

    print(f"[OK] Saved IG-AU summary workbook: {args.out}")
    print(f"     videos: {len(option_a)}")
    print(f"     per-AU rows: {len(per_au)}")
    print(f"     low-support rows: {len(low_support)}")


if __name__ == "__main__":
    main()
