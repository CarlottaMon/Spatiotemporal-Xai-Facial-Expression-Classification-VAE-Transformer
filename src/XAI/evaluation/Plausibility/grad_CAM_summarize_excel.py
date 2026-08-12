#!/usr/bin/env python3
"""
Aggregate Grad-CAM ROI spatial plausibility outputs into one workbook.

The per-video ROI evaluator already computes area-normalized relevance
densities and class-specific scores. This script performs only the aggregation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


ROI_NAMES = (
    "brow_upper_face",
    "eyes",
    "nose_upper_lip",
    "lower_mouth_chin",
)

VIDEO_METRICS = (
    "pain_specific_area_norm_score",
    "disgust_specific_area_norm_score",
    "shared_area_norm_score",
    "expected_specific_area_norm_score",
    "alternative_specific_area_norm_score",
    "expected_minus_alternative_area_norm",
)


def normalize_label(value: Any) -> str | None:
    if value is None:
        return None

    text = str(value).strip().lower()

    if text in {"0", "pain", "schmerz"}:
        return "pain"
    if text in {"1", "disgust", "ekel"}:
        return "disgust"

    return text or None


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_video_row(
    summary_path: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    metadata = payload.get("metadata", {})
    summary = payload.get("summary", {})

    actual_label = normalize_label(
        metadata.get("actual_label")
    )
    predicted_label = normalize_label(
        metadata.get("predicted_label")
    )
    target_label = normalize_label(
        metadata.get("target_label")
        or summary.get("explained_label")
    )

    row: dict[str, Any] = {
        "video_id": metadata.get("video_id"),
        "model_name": metadata.get("model_name"),
        "split": metadata.get("split"),
        "actual_label": actual_label,
        "predicted_label": predicted_label,
        "target_label": target_label,
        "prediction_correct":
            metadata.get("prediction_correct"),
        "target_is_actual": (
            target_label == actual_label
            if target_label is not None
            and actual_label is not None
            else None
        ),
        "target_is_predicted": (
            target_label == predicted_label
            if target_label is not None
            and predicted_label is not None
            else None
        ),
        "n_frames_evaluated":
            summary.get("n_frames_evaluated"),
        "summary_json": str(summary_path),
    }

    for metric in VIDEO_METRICS:
        stats = summary.get(metric, {})
        row[f"{metric}_mean"] = (
            stats.get("mean")
            if isinstance(stats, dict)
            else None
        )
        row[f"{metric}_std"] = (
            stats.get("std")
            if isinstance(stats, dict)
            else None
        )

    for roi in ROI_NAMES:
        area = summary.get(
            "roi_area_fractions",
            {},
        ).get(roi)

        raw_stats = summary.get(
            "roi_fraction_stats",
            {},
        ).get(roi, {})

        norm_stats = summary.get(
            "roi_area_norm_stats",
            {},
        ).get(roi, {})

        row[f"roi_area_fraction__{roi}"] = area
        row[f"roi_fraction__{roi}_mean"] = (
            raw_stats.get("mean")
            if isinstance(raw_stats, dict)
            else None
        )
        row[f"roi_area_norm__{roi}_mean"] = (
            norm_stats.get("mean")
            if isinstance(norm_stats, dict)
            else None
        )

    return row


def read_frame_table(
    summary_path: Path,
    payload: dict[str, Any],
) -> pd.DataFrame:
    outputs = payload.get("outputs", {})
    frame_path = outputs.get("frame_csv")

    if frame_path:
        path = Path(frame_path)
    else:
        video_id = payload.get(
            "metadata",
            {},
        ).get("video_id")

        path = summary_path.with_name(
            f"{video_id}_gradcam_roi_frames.csv"
        )

    if not path.exists():
        return pd.DataFrame()

    frame_df = pd.read_csv(path)

    metadata = payload.get("metadata", {})

    frame_df.insert(
        0,
        "video_id",
        metadata.get("video_id"),
    )
    frame_df.insert(
        1,
        "actual_label",
        normalize_label(
            metadata.get("actual_label")
        ),
    )
    frame_df.insert(
        2,
        "predicted_label",
        normalize_label(
            metadata.get("predicted_label")
        ),
    )
    frame_df.insert(
        3,
        "target_label",
        normalize_label(
            metadata.get("target_label")
        ),
    )

    return frame_df


def collect(
    root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_paths = sorted(
        root.rglob("*_gradcam_roi_summary.json")
    )

    video_rows = []
    frame_tables = []

    for summary_path in summary_paths:
        payload = read_json(summary_path)

        video_rows.append(
            extract_video_row(
                summary_path,
                payload,
            )
        )

        frame_table = read_frame_table(
            summary_path,
            payload,
        )

        if not frame_table.empty:
            frame_tables.append(frame_table)

    video_summary = pd.DataFrame(video_rows)

    frame_level = (
        pd.concat(
            frame_tables,
            ignore_index=True,
        )
        if frame_tables
        else pd.DataFrame()
    )

    return video_summary, frame_level


def summarize_subset(
    df: pd.DataFrame,
    group_name: str,
    group_value: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "group_name": group_name,
        "group_value": group_value,
        "n_videos": int(len(df)),
    }

    if df.empty:
        return row

    delta = pd.to_numeric(
        df[
            "expected_minus_alternative_area_norm_mean"
        ],
        errors="coerce",
    ).dropna()

    if not delta.empty:
        row.update({
            "contrast_mean": float(delta.mean()),
            "contrast_median": float(delta.median()),
            "contrast_std": (
                float(delta.std(ddof=1))
                if len(delta) > 1
                else 0.0
            ),
            "n_positive_contrast":
                int((delta > 0).sum()),
            "percent_positive_contrast":
                float((delta > 0).mean() * 100.0),
        })

    for metric in (
        "expected_specific_area_norm_score_mean",
        "alternative_specific_area_norm_score_mean",
        "pain_specific_area_norm_score_mean",
        "disgust_specific_area_norm_score_mean",
        "shared_area_norm_score_mean",
    ):
        values = pd.to_numeric(
            df[metric],
            errors="coerce",
        ).dropna()

        if not values.empty:
            row[metric] = float(values.mean())

    return row


def build_thesis_summary(
    video_summary: pd.DataFrame,
) -> pd.DataFrame:
    if video_summary.empty:
        return pd.DataFrame()

    rows = [
        summarize_subset(
            video_summary,
            "all",
            "all",
        )
    ]

    if "prediction_correct" in video_summary:
        for value in (True, False):
            rows.append(
                summarize_subset(
                    video_summary[
                        video_summary[
                            "prediction_correct"
                        ] == value
                    ],
                    "prediction_correct",
                    str(value).lower(),
                )
            )

    for column in (
        "target_label",
        "actual_label",
    ):
        if column not in video_summary:
            continue

        for label in ("pain", "disgust"):
            rows.append(
                summarize_subset(
                    video_summary[
                        video_summary[column] == label
                    ],
                    column,
                    label,
                )
            )

    if {
        "actual_label",
        "prediction_correct",
    }.issubset(video_summary.columns):
        for label in ("pain", "disgust"):
            for correct in (True, False):
                subset = video_summary[
                    (
                        video_summary["actual_label"]
                        == label
                    )
                    & (
                        video_summary[
                            "prediction_correct"
                        ] == correct
                    )
                ]

                rows.append(
                    summarize_subset(
                        subset,
                        "actual_label_x_correct",
                        (
                            f"{label} | "
                            f"correct={str(correct).lower()}"
                        ),
                    )
                )

    return pd.DataFrame(rows)


def build_roi_stats(
    video_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for _, video in video_summary.iterrows():
        for roi in ROI_NAMES:
            rows.append({
                "video_id": video.get("video_id"),
                "actual_label":
                    video.get("actual_label"),
                "predicted_label":
                    video.get("predicted_label"),
                "target_label":
                    video.get("target_label"),
                "roi": roi,
                "area_fraction":
                    video.get(
                        f"roi_area_fraction__{roi}"
                    ),
                "relevance_fraction_mean":
                    video.get(
                        f"roi_fraction__{roi}_mean"
                    ),
                "area_normalized_relevance_mean":
                    video.get(
                        f"roi_area_norm__{roi}_mean"
                    ),
            })

    return pd.DataFrame(rows)



def write_excel(
    out: Path,
    root: Path,
    video_summary: pd.DataFrame,
    frame_level: pd.DataFrame,
) -> None:
    thesis_summary = build_thesis_summary(
        video_summary
    )
    roi_stats = build_roi_stats(
        video_summary
    )

    readme = pd.DataFrame(
        [
            [
                "Purpose",
                (
                    "Aggregated Grad-CAM ROI spatial "
                    "plausibility results."
                ),
            ],
            ["Input root", str(root)],
            [
                "Primary metric",
                (
                    "expected_minus_alternative_area_norm; "
                    "positive values indicate stronger "
                    "area-normalized relevance in the ROI "
                    "group associated with the explained class."
                ),
            ],
            [
                "Area normalization",
                (
                    "Computed in the per-video ROI evaluator "
                    "before aggregation, using the relative "
                    "number of Grad-CAM heatmap pixels covered "
                    "by each ROI."
                ),
            ],
            [
                "Shared ROI",
                (
                    "nose_upper_lip is reported separately "
                    "and excluded from the class-specific "
                    "contrast."
                ),
            ],
            [
                "Frame handling",
                (
                    "ROI metrics are computed for each valid, "
                    "non-padding frame."
                ),
            ],
        ],
        columns=["Item", "Description"],
    )

    out.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pd.ExcelWriter(
        out,
        engine="openpyxl",
    ) as writer:
        readme.to_excel(
            writer,
            sheet_name="README",
            index=False,
        )
        thesis_summary.to_excel(
            writer,
            sheet_name="thesis_summary",
            index=False,
        )
        video_summary.to_excel(
            writer,
            sheet_name="video_summary",
            index=False,
        )
        roi_stats.to_excel(
            writer,
            sheet_name="roi_stats",
            index=False,
        )

        if not frame_level.empty:
            frame_level.to_excel(
                writer,
                sheet_name="frame_level",
                index=False,
            )

        for worksheet in writer.sheets.values():
            worksheet.freeze_panes = "A2"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize Grad-CAM ROI spatial "
            "plausibility outputs."
        )
    )
    parser.add_argument(
        "--root",
        required=True,
    )
    parser.add_argument(
        "--out",
        required=True,
    )
    args = parser.parse_args()

    root = Path(
        args.root
    ).expanduser().resolve()

    out = Path(
        args.out
    ).expanduser().resolve()

    video_summary, frame_level = collect(root)

    if video_summary.empty:
        raise RuntimeError(
            f"No Grad-CAM ROI summaries found below {root}"
        )

    write_excel(
        out,
        root,
        video_summary,
        frame_level,
    )

    print(
        f"[OK] Saved Grad-CAM ROI workbook: {out}"
    )
    print(
        f"     videos: {len(video_summary)}"
    )
    print(
        f"     frame rows: {len(frame_level)}"
    )


if __name__ == "__main__":
    main()