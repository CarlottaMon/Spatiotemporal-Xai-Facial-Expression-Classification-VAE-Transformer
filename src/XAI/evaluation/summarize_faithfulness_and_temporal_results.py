#!/usr/bin/env python3
"""
Aggregate faithfulness and descriptive temporal XAI results into a compact Excel workbook.

Expected per-video files:
- <video_id>_xai_faithfulness.json
- <video_id>_xai_faithfulness_metadata.json
- <video_id>_ig_temporal_summary.json
- <video_id>_gradcam_temporal_summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize faithfulness and descriptive temporal XAI results into a compact Excel workbook.")
    parser.add_argument(
        "--root",
        required=True,
        help="Root directory containing the new per-video faithfulness outputs.",
    )
    parser.add_argument(
        "--temporal_root",
        default=None,
        help=(
            "Optional root containing the existing IG and Grad-CAM temporal "
            "summaries. Defaults to --root."
        ),
    )
    parser.add_argument("--out", required=True, help="Output .xlsx path.")
    parser.add_argument("--input_window_start", type=float, default=1.5)
    parser.add_argument("--input_window_end", type=float, default=8.5)
    parser.add_argument("--topk_window", type=int, default=5)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def flatten_scalars(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}

    if isinstance(obj, dict):
        for key, value in obj.items():
            new_key = f"{prefix}.{key}" if prefix else str(key)

            if is_scalar(value):
                out[new_key] = value
            elif isinstance(value, dict):
                out.update(flatten_scalars(value, new_key))
            elif isinstance(value, list):
                if all(is_scalar(item) for item in value):
                    out[new_key] = json.dumps(value, ensure_ascii=False)
                else:
                    out[f"{new_key}.__len__"] = len(value)

    return out


def first_existing(flat: dict[str, Any], candidates: list[str]) -> Any:
    for key in candidates:
        if key in flat:
            return flat[key]
    return None


def to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def safe_subtract(a: Any, b: Any) -> float | None:
    a = to_float_or_none(a)
    b = to_float_or_none(b)
    if a is None or b is None:
        return None
    return a - b


def relative_position(time_sec: Any, start: float, end: float) -> float | None:
    """
    Relative position within the selected model input window.
    0.0 = start of input window, 1.0 = end of input window.
    """
    t = to_float_or_none(time_sec)
    if t is None or end <= start:
        return None
    return (t - start) / (end - start)


def compact_metadata(video_id: str, *payloads: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}

    for payload in payloads:
        if not payload:
            continue
        merged.update(flatten_scalars(payload))

    return {
        "video_id": video_id,
        "model_name": first_existing(
            merged,
            [
                "metadata.source_model_name",
                "source_model_name",
                "metadata.model_name",
                "model_name",
                "metadata.metadata.model_name",
                "metadata.output_model_name",
                "output_model_name",
            ],
        ),
        "split": first_existing(merged, ["metadata.split", "split", "metadata.metadata.split"]),
        "actual_label": first_existing(
            merged,
            [
                "metadata.actual_label",
                "metadata.true_label",
                "metadata.ground_truth_label",
                "actual_label",
                "true_label",
                "ground_truth_label",
            ],
        ),
        "predicted_label": first_existing(
            merged,
            ["metadata.predicted_label", "predicted_label", "metadata.pred_label", "pred_label"],
        ),
        "target_label": first_existing(merged, ["metadata.target_label", "target_label", "summary.target_label"]),
        "target_class": first_existing(merged, ["metadata.target_class", "target_class"]),
    }


def compact_faithfulness(video_id: str, faithfulness: dict[str, Any] | None) -> dict[str, Any] | None:
    if not faithfulness:
        return None

    flat = flatten_scalars(faithfulness)

    ig_top_prob = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.top_ig_curve.prob_drop_total",
            "temporal_deletion.top_ig_curve.prob_drop_total",
        ],
    )
    ig_random_prob = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.random_summary.prob_drop_total_mean",
            "temporal_deletion.random_summary.prob_drop_total_mean",
        ],
    )

    ig_top_score = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.top_ig_curve.score_drop_total",
            "temporal_deletion.top_ig_curve.score_drop_total",
        ],
    )
    ig_random_score = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.random_summary.score_drop_total_mean",
            "temporal_deletion.random_summary.score_drop_total_mean",
        ],
    )

    ig_top_auc = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.top_ig_curve.auc",
            "temporal_deletion.top_ig_curve.auc",
        ],
    )
    ig_random_auc = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.random_summary.auc_mean",
            "temporal_deletion.random_summary.auc_mean",
        ],
    )

    ig_top_flip_step = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.top_ig_curve.first_flip_step",
            "temporal_deletion.top_ig_curve.first_flip_step",
        ],
    )
    ig_random_flip_step_mean = first_existing(
        flat,
        [
            "temporal_embedding_perturbation.random_summary.first_flip_step_mean",
            "temporal_deletion.random_summary.first_flip_step_mean",
        ],
    )

    gc_top_prob = first_existing(flat, ["spatial_occlusion.top_regions.prob_drop"])
    gc_random_prob = first_existing(flat, ["spatial_occlusion.random_regions_summary.prob_drop_mean"])

    gc_top_score = first_existing(flat, ["spatial_occlusion.top_regions.score_drop"])
    gc_random_score = first_existing(flat, ["spatial_occlusion.random_regions_summary.score_drop_mean"])

    return {
        "video_id": video_id,
        "IG_method": first_existing(
            flat,
            [
                "temporal_embedding_perturbation.method",
                "temporal_deletion.method",
            ],
        ),
        "IG_perturbation": first_existing(
            flat,
            [
                "temporal_embedding_perturbation.perturbation",
                "temporal_deletion.perturbation",
            ],
        ),
        "GradCAM_frame_selection_method": first_existing(
            flat,
            ["spatial_occlusion.frame_selection_method"],
        ),
        "GradCAM_fill_value_normalized": first_existing(
            flat,
            ["spatial_occlusion.fill_value_normalized"],
        ),

        "IG_top_del_prob_drop": ig_top_prob,
        "IG_random_del_prob_drop": ig_random_prob,
        "IG_top_minus_random_del_prob_drop": safe_subtract(ig_top_prob, ig_random_prob),

        "IG_top_del_score_drop": ig_top_score,
        "IG_random_del_score_drop": ig_random_score,
        "IG_top_minus_random_del_score_drop": safe_subtract(ig_top_score, ig_random_score),

        "IG_top_del_auc": ig_top_auc,
        "IG_random_del_auc": ig_random_auc,
        "IG_random_minus_top_del_auc": safe_subtract(ig_random_auc, ig_top_auc),

        "IG_top_del_flip": ig_top_flip_step is not None,
        "IG_top_del_first_flip_step": ig_top_flip_step,
        "IG_random_del_first_flip_step_mean": ig_random_flip_step_mean,

        "GradCAM_top_occ_prob_drop": gc_top_prob,
        "GradCAM_random_occ_prob_drop": gc_random_prob,
        "GradCAM_top_minus_random_occ_prob_drop": safe_subtract(gc_top_prob, gc_random_prob),

        "GradCAM_top_occ_score_drop": gc_top_score,
        "GradCAM_random_occ_score_drop": gc_random_score,
        "GradCAM_top_minus_random_occ_score_drop": safe_subtract(gc_top_score, gc_random_score),

        "GradCAM_top_occ_pred_changed": first_existing(flat, ["spatial_occlusion.top_regions.pred_changed"]),
        "GradCAM_random_occ_pred_changed_mean": first_existing(
            flat,
            ["spatial_occlusion.random_regions_summary.pred_changed_mean"],
        ),
    }


def get_top_frames(summary: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not summary:
        return []

    top_frames = summary.get("summary", {}).get("top_frames", [])
    if not isinstance(top_frames, list):
        return []

    return [row for row in top_frames if isinstance(row, dict)]


def topk_time_stats(
    top_frames: list[dict[str, Any]],
    input_window_start: float,
    input_window_end: float,
    topk: int,
) -> dict[str, float | None]:
    if not top_frames:
        return {
            "mean_time_sec": None,
            "min_time_sec": None,
            "max_time_sec": None,
            "mean_relative_position": None,
            "min_relative_position": None,
            "max_relative_position": None,
        }

    selected = top_frames[:topk]
    times = [to_float_or_none(row.get("time_sec")) for row in selected]
    times = [t for t in times if t is not None]

    if not times:
        return {
            "mean_time_sec": None,
            "min_time_sec": None,
            "max_time_sec": None,
            "mean_relative_position": None,
            "min_relative_position": None,
            "max_relative_position": None,
        }

    rels = [relative_position(t, input_window_start, input_window_end) for t in times]
    rels = [r for r in rels if r is not None]

    return {
        "mean_time_sec": float(sum(times) / len(times)),
        "min_time_sec": float(min(times)),
        "max_time_sec": float(max(times)),
        "mean_relative_position": float(sum(rels) / len(rels)) if rels else None,
        "min_relative_position": float(min(rels)) if rels else None,
        "max_relative_position": float(max(rels)) if rels else None,
    }


def compact_ig(
    video_id: str,
    ig_summary: dict[str, Any] | None,
    input_window_start: float,
    input_window_end: float,
    topk_window: int,
) -> dict[str, Any] | None:
    if not ig_summary:
        return None

    metadata = ig_summary.get("metadata", {})
    summary = ig_summary.get("summary", {})
    top_frames = get_top_frames(ig_summary)
    top = top_frames[0] if top_frames else {}
    top_time = top.get("time_sec")
    topk_stats = topk_time_stats(top_frames, input_window_start, input_window_end, topk_window)

    return {
        "video_id": video_id,
        "target_label": metadata.get("target_label"),
        "target_class": metadata.get("target_class"),
        "ig_steps": metadata.get("ig_steps"),
        "n_frames": summary.get("n_frames"),

        "ig_score_min": summary.get("ig_score_min"),
        "ig_score_max": summary.get("ig_score_max"),
        "ig_score_mean": summary.get("ig_score_mean"),

        "IG_topF_position": top.get("selected_frame_position_1based"),
        "IG_topF_original_frame_number": top.get("original_frame_number"),
        "IG_topF_time_sec": top_time,
        "IG_topF_relative_position": relative_position(top_time, input_window_start, input_window_end),
        "IG_topF_ig_score": top.get("ig_score"),

        f"IG_top{topk_window}F_mean_time_sec": topk_stats["mean_time_sec"],
        f"IG_top{topk_window}F_min_time_sec": topk_stats["min_time_sec"],
        f"IG_top{topk_window}F_max_time_sec": topk_stats["max_time_sec"],
        f"IG_top{topk_window}F_mean_relative_position": topk_stats["mean_relative_position"],
        f"IG_top{topk_window}F_min_relative_position": topk_stats["min_relative_position"],
        f"IG_top{topk_window}F_max_relative_position": topk_stats["max_relative_position"],
    }


def compact_gradcam(
    video_id: str,
    gradcam_summary: dict[str, Any] | None,
    input_window_start: float,
    input_window_end: float,
    topk_window: int,
) -> dict[str, Any] | None:
    if not gradcam_summary:
        return None

    metadata = gradcam_summary.get("metadata", {})
    summary = gradcam_summary.get("summary", {})
    top_frames = get_top_frames(gradcam_summary)
    top = top_frames[0] if top_frames else {}
    top_time = top.get("time_sec")
    topk_stats = topk_time_stats(top_frames, input_window_start, input_window_end, topk_window)

    return {
        "video_id": video_id,
        "target_label": metadata.get("target_label"),
        "target_class": metadata.get("target_class"),
        "cam_threshold": metadata.get("cam_threshold") or summary.get("cam_threshold"),
        "n_frames": summary.get("n_frames"),

        "cam_mean_min": summary.get("cam_mean_min"),
        "cam_mean_max": summary.get("cam_mean_max"),
        "cam_mean_mean": summary.get("cam_mean_mean"),

        "GradCAM_topF_position": top.get("selected_frame_position_1based"),
        "GradCAM_topF_original_frame_number": top.get("original_frame_number"),
        "GradCAM_topF_time_sec": top_time,
        "GradCAM_topF_relative_position": relative_position(top_time, input_window_start, input_window_end),
        "GradCAM_topF_cam_mean": top.get("cam_mean"),

        f"GradCAM_top{topk_window}F_mean_time_sec": topk_stats["mean_time_sec"],
        f"GradCAM_top{topk_window}F_min_time_sec": topk_stats["min_time_sec"],
        f"GradCAM_top{topk_window}F_max_time_sec": topk_stats["max_time_sec"],
        f"GradCAM_top{topk_window}F_mean_relative_position": topk_stats["mean_relative_position"],
        f"GradCAM_top{topk_window}F_min_relative_position": topk_stats["min_relative_position"],
        f"GradCAM_top{topk_window}F_max_relative_position": topk_stats["max_relative_position"],
    }


def top_frames_by_rank(summary_json: dict[str, Any] | None, score_key: str, prefix: str) -> dict[int, dict[str, Any]]:
    top_frames = get_top_frames(summary_json)
    out = {}

    for rank, row in enumerate(top_frames, start=1):
        out[rank] = {
            f"{prefix}_frame_position": row.get("selected_frame_position_1based"),
            f"{prefix}_original_frame_number": row.get("original_frame_number"),
            f"{prefix}_time_sec": row.get("time_sec"),
            f"{prefix}_{score_key}": row.get(score_key),
        }

    return out


def extract_paired_top_frames(
    video_id: str,
    ig_summary: dict[str, Any] | None,
    gradcam_summary: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    ig = top_frames_by_rank(ig_summary, "ig_score", "IG")
    gc = top_frames_by_rank(gradcam_summary, "cam_mean", "GradCAM")
    max_rank = max(list(ig.keys()) + list(gc.keys()) + [0])

    rows = []
    for rank in range(1, max_rank + 1):
        row = {"video_id": video_id, "top_rank": rank}
        row.update(ig.get(rank, {}))
        row.update(gc.get(rank, {}))

        ig_pos = row.get("IG_frame_position")
        gc_pos = row.get("GradCAM_frame_position")
        row["same_selected_position"] = (ig_pos == gc_pos) if ig_pos is not None and gc_pos is not None else None

        ig_time = to_float_or_none(row.get("IG_time_sec"))
        gc_time = to_float_or_none(row.get("GradCAM_time_sec"))
        row["IG_GradCAM_abs_time_diff_sec"] = abs(ig_time - gc_time) if ig_time is not None and gc_time is not None else None

        rows.append(row)

    return rows


def summarize_numeric_column(
    df: pd.DataFrame,
    sheet: str,
    column: str,
    positive_meaning: str | None = None,
) -> dict[str, Any] | None:
    if column not in df.columns:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()
    if values.empty:
        return None

    row: dict[str, Any] = {
        "source_sheet": sheet,
        "metric": column,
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


def build_testset_summary(
    faithfulness: pd.DataFrame,
    ig_summary: pd.DataFrame,
    gradcam_summary: pd.DataFrame,
    top_frames: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    faithfulness_metrics = [
        ("IG_top_del_prob_drop", None),
        ("IG_random_del_prob_drop", None),
        ("IG_top_minus_random_del_prob_drop", "positive = top IG deletion caused larger probability drop than random deletion"),
        ("IG_top_del_score_drop", None),
        ("IG_random_del_score_drop", None),
        ("IG_top_minus_random_del_score_drop", "positive = top IG deletion caused larger score drop than random deletion"),
        ("IG_top_del_auc", None),
        ("IG_random_del_auc", None),
        ("IG_random_minus_top_del_auc", "positive = top IG deletion had lower deletion AUC than random deletion"),
        ("GradCAM_top_occ_prob_drop", None),
        ("GradCAM_random_occ_prob_drop", None),
        ("GradCAM_top_minus_random_occ_prob_drop", "positive = top Grad-CAM occlusion caused larger probability drop than random occlusion"),
        ("GradCAM_top_occ_score_drop", None),
        ("GradCAM_random_occ_score_drop", None),
        ("GradCAM_top_minus_random_occ_score_drop", "positive = top Grad-CAM occlusion caused larger score drop than random occlusion"),
    ]

    for col, positive_meaning in faithfulness_metrics:
        row = summarize_numeric_column(faithfulness, "faithfulness", col, positive_meaning)
        if row is not None:
            rows.append(row)

    ig_temporal_metrics = [
        "IG_topF_time_sec",
        "IG_topF_relative_position",
        "IG_top5F_mean_time_sec",
        "IG_top5F_min_time_sec",
        "IG_top5F_max_time_sec",
        "IG_top5F_mean_relative_position",
        "IG_top5F_min_relative_position",
        "IG_top5F_max_relative_position",
    ]

    for col in ig_temporal_metrics:
        row = summarize_numeric_column(ig_summary, "ig_temporal", col)
        if row is not None:
            rows.append(row)

    gradcam_temporal_metrics = [
        "GradCAM_topF_time_sec",
        "GradCAM_topF_relative_position",
        "GradCAM_top5F_mean_time_sec",
        "GradCAM_top5F_min_time_sec",
        "GradCAM_top5F_max_time_sec",
        "GradCAM_top5F_mean_relative_position",
        "GradCAM_top5F_min_relative_position",
        "GradCAM_top5F_max_relative_position",
    ]

    for col in gradcam_temporal_metrics:
        row = summarize_numeric_column(gradcam_summary, "gradcam_temporal", col)
        if row is not None:
            rows.append(row)

    row = summarize_numeric_column(top_frames, "top_frames", "IG_GradCAM_abs_time_diff_sec")
    if row is not None:
        rows.append(row)

    if "same_selected_position" in top_frames.columns:
        same = top_frames["same_selected_position"].dropna()
        if not same.empty:
            same_bool = same.astype(bool)
            rows.append(
                {
                    "source_sheet": "top_frames",
                    "metric": "same_selected_position",
                    "n": int(same_bool.shape[0]),
                    "mean": float(same_bool.mean()),
                    "std": None,
                    "median": None,
                    "min": None,
                    "max": None,
                    "n_positive": int(same_bool.sum()),
                    "percent_positive": float(same_bool.mean() * 100.0),
                    "positive_meaning": "positive = IG and Grad-CAM selected the same sequence position at the same rank",
                }
            )

    return pd.DataFrame(rows)


def collect(
    root: Path,
    temporal_root: Path,
    input_window_start: float,
    input_window_end: float,
    topk_window: int,
):
    video_dirs = sorted([p for p in root.iterdir() if p.is_dir()])

    completeness_rows = []
    metadata_rows = []
    faithfulness_rows = []
    ig_rows = []
    gradcam_rows = []
    top_rows = []

    for video_dir in video_dirs:
        video_id = video_dir.name
        temporal_video_dir = temporal_root / video_id

        faithfulness_json = video_dir / f"{video_id}_xai_faithfulness.json"
        faithfulness_meta_json = video_dir / f"{video_id}_xai_faithfulness_metadata.json"

        ig_summary_json = temporal_video_dir / f"{video_id}_ig_temporal_summary.json"
        ig_xlsx = temporal_video_dir / f"{video_id}_ig_temporal.xlsx"
        ig_png = temporal_video_dir / f"{video_id}_ig_temporal.png"

        gradcam_summary_json = temporal_video_dir / f"{video_id}_gradcam_temporal_summary.json"
        gradcam_xlsx = temporal_video_dir / f"{video_id}_gradcam_temporal.xlsx"
        gradcam_png = temporal_video_dir / f"{video_id}_gradcam_temporal.png"

        faithfulness = read_json(faithfulness_json)
        faithfulness_meta = read_json(faithfulness_meta_json)
        ig_summary = read_json(ig_summary_json)
        gradcam_summary = read_json(gradcam_summary_json)

        completeness_rows.append(
            {
                "video_id": video_id,
                "complete": (
                    faithfulness_json.exists()
                    and faithfulness_meta_json.exists()
                    and ig_summary_json.exists()
                    and ig_xlsx.exists()
                    and ig_png.exists()
                    and gradcam_summary_json.exists()
                    and gradcam_xlsx.exists()
                    and gradcam_png.exists()
                ),
                "has_faithfulness": faithfulness_json.exists(),
                "has_ig_temporal": ig_summary_json.exists() and ig_xlsx.exists() and ig_png.exists(),
                "has_gradcam_temporal": gradcam_summary_json.exists() and gradcam_xlsx.exists() and gradcam_png.exists(),
            }
        )

        metadata_rows.append(compact_metadata(video_id, faithfulness_meta, ig_summary, gradcam_summary))

        faith_row = compact_faithfulness(video_id, faithfulness)
        if faith_row:
            faithfulness_rows.append(faith_row)

        ig_row = compact_ig(video_id, ig_summary, input_window_start, input_window_end, topk_window)
        if ig_row:
            ig_rows.append(ig_row)

        gradcam_row = compact_gradcam(video_id, gradcam_summary, input_window_start, input_window_end, topk_window)
        if gradcam_row:
            gradcam_rows.append(gradcam_row)

        top_rows.extend(extract_paired_top_frames(video_id, ig_summary, gradcam_summary))

    return (
        pd.DataFrame(metadata_rows),
        pd.DataFrame(completeness_rows),
        pd.DataFrame(faithfulness_rows),
        pd.DataFrame(ig_rows),
        pd.DataFrame(gradcam_rows),
        pd.DataFrame(top_rows),
    )


def write_excel(
    out: Path,
    root: Path,
    temporal_root: Path,
    metadata: pd.DataFrame,
    completeness: pd.DataFrame,
    faithfulness: pd.DataFrame,
    ig_summary: pd.DataFrame,
    gradcam_summary: pd.DataFrame,
    top_frames: pd.DataFrame,
    testset_summary: pd.DataFrame,
) -> None:
    readme = pd.DataFrame(
        [
            ["Purpose", "Compact faithfulness and temporal XAI summary for all evaluated test videos."],
            ["Faithfulness root", str(root)],
            ["Temporal-summary root", str(temporal_root)],
            ["metadata", "One row per video with shared metadata only."],
            ["completeness", "One row per video; compact file completeness check."],
            ["faithfulness", "Per-video IG embedding-perturbation and Grad-CAM spatial-occlusion metrics. Positive top-minus-random drops support faithfulness. For AUC, positive random-minus-top supports faithfulness."],
            ["ig_temporal", "Compact normalized positive IG support summary per video, including relative positions within the selected model input window."],
            ["gradcam_temporal", "Compact temporal summary of spatial Grad-CAM evidence per video, including relative positions within the selected model input window."],
            ["top_frames", "Paired top-k IG and Grad-CAM temporal frames by rank."],
            ["testset_summary", "Aggregated descriptive statistics across all evaluated test videos."],
            ["AUC note", "Deletion AUC summarizes the whole deletion probability curve. Lower top AUC indicates earlier/stronger target-probability decrease."],
        ],
        columns=["Item", "Description"],
    )

    out.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        readme.to_excel(writer, "README", index=False)
        metadata.to_excel(writer, "metadata", index=False)
        completeness.to_excel(writer, "completeness", index=False)
        faithfulness.to_excel(writer, "faithfulness", index=False)
        ig_summary.to_excel(writer, "ig_temporal", index=False)
        gradcam_summary.to_excel(writer, "gradcam_temporal", index=False)
        top_frames.to_excel(writer, "top_frames", index=False)
        testset_summary.to_excel(writer, "testset_summary", index=False)

        for sheet_name, df in {
            "README": readme,
            "metadata": metadata,
            "completeness": completeness,
            "faithfulness": faithfulness,
            "ig_temporal": ig_summary,
            "gradcam_temporal": gradcam_summary,
            "top_frames": top_frames,
            "testset_summary": testset_summary,
        }.items():
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"

            for col_idx, col_name in enumerate(df.columns, start=1):
                width = min(max(len(str(col_name)) + 2, 12), 42)
                col_letter = ws.cell(row=1, column=col_idx).column_letter
                ws.column_dimensions[col_letter].width = width

                # Display small XAI values as fixed decimals instead of scientific notation.
                # Values are not rounded internally; this only changes Excel formatting.
                if col_name in {
                    "mean",
                    "std",
                    "median",
                    "min",
                    "max",
                    "percent_positive",
                } or str(col_name).endswith((
                    "_drop",
                    "_auc",
                    "_score",
                    "_position",
                    "_relative_position",
                    "_time_sec",
                    "_diff_sec",
                    "_cam_mean",
                    "_ig_score",
                )):
                    for row_idx in range(2, ws.max_row + 1):
                        ws.cell(row=row_idx, column=col_idx).number_format = "0.00000"


def main() -> None:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()
    temporal_root = (
        Path(args.temporal_root).expanduser().resolve()
        if args.temporal_root
        else root
    )
    out = Path(args.out).expanduser().resolve()

    if not root.exists():
        raise FileNotFoundError(
            f"Faithfulness root does not exist: {root}"
        )

    if not temporal_root.exists():
        raise FileNotFoundError(
            f"Temporal-summary root does not exist: {temporal_root}"
        )

    metadata, completeness, faithfulness, ig_summary, gradcam_summary, top_frames = collect(
        root=root,
        temporal_root=temporal_root,
        input_window_start=float(args.input_window_start),
        input_window_end=float(args.input_window_end),
        topk_window=int(args.topk_window),
    )

    testset_summary = build_testset_summary(
        faithfulness=faithfulness,
        ig_summary=ig_summary,
        gradcam_summary=gradcam_summary,
        top_frames=top_frames,
    )

    write_excel(
        out=out,
        root=root,
        temporal_root=temporal_root,
        metadata=metadata,
        completeness=completeness,
        faithfulness=faithfulness,
        ig_summary=ig_summary,
        gradcam_summary=gradcam_summary,
        top_frames=top_frames,
        testset_summary=testset_summary,
    )

    n_complete = int(completeness["complete"].sum()) if not completeness.empty else 0

    print(f"[OK] Saved compact faithfulness and temporal XAI summary workbook: {out}")
    print(f"     videos: {len(completeness)}")
    print(f"     complete: {n_complete}/{len(completeness)}")
    print(f"     faithfulness rows: {len(faithfulness)}")
    print(f"     IG rows: {len(ig_summary)}")
    print(f"     Grad-CAM rows: {len(gradcam_summary)}")
    print(f"     paired top-frame rows: {len(top_frames)}")
    print(f"     testset summary rows: {len(testset_summary)}")


if __name__ == "__main__":
    main()
