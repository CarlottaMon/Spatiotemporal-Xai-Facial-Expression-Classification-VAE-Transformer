#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROI_BOXES = {
    "brow_upper_face": (0.18, 0.12, 0.82, 0.38),
    "eyes": (0.12, 0.27, 0.88, 0.50),
    "nose_upper_lip": (0.28, 0.48, 0.72, 0.78),
    "lower_mouth_chin": (0.22, 0.78, 0.78, 0.995),
}
ROI_NAMES = list(ROI_BOXES)
ROI_AREAS = {r: (x2 - x1) * (y2 - y1) for r, (x1, y1, x2, y2) in ROI_BOXES.items()}


def norm_label(x: object) -> str:
    s = str(x).strip().lower()
    if s in {"pain", "0"}:
        return "pain"
    if s in {"disgust", "ekel", "1"}:
        return "disgust"
    return s


def to_bool(x: object) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"true", "1", "yes", "y"}


def add_area_norm(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    required = ["video_id", "target_label"] + [f"roi_fraction__{r}" for r in ROI_NAMES]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in frame_level sheet: {missing}")

    for col in ["actual_label", "predicted_label", "target_label"]:
        if col in df.columns:
            df[col] = df[col].map(norm_label)

    if "prediction_correct" in df.columns:
        df["prediction_correct"] = df["prediction_correct"].map(to_bool)
    elif {"actual_label", "predicted_label"}.issubset(df.columns):
        df["prediction_correct"] = df["actual_label"] == df["predicted_label"]

    for roi in ROI_NAMES:
        df[f"roi_area_norm__{roi}"] = df[f"roi_fraction__{roi}"].astype(float) / ROI_AREAS[roi]

    df["pain_specific_area_norm_score"] = (
        df["roi_area_norm__brow_upper_face"] + df["roi_area_norm__eyes"]
    ) / 2.0
    df["disgust_specific_area_norm_score"] = df["roi_area_norm__lower_mouth_chin"]
    df["shared_area_norm_score"] = df["roi_area_norm__nose_upper_lip"]

    is_pain = df["target_label"] == "pain"
    df["expected_specific_area_norm_score"] = np.where(
        is_pain, df["pain_specific_area_norm_score"], df["disgust_specific_area_norm_score"]
    )
    df["alternative_specific_area_norm_score"] = np.where(
        is_pain, df["disgust_specific_area_norm_score"], df["pain_specific_area_norm_score"]
    )
    df["expected_minus_alternative_area_norm"] = (
        df["expected_specific_area_norm_score"] - df["alternative_specific_area_norm_score"]
    )

    norm_cols = [f"roi_area_norm__{r}" for r in ROI_NAMES]
    df["top_roi_area_norm"] = df[norm_cols].idxmax(axis=1).str.replace("roi_area_norm__", "", regex=False)
    df.loc[df[norm_cols].max(axis=1) <= 0, "top_roi_area_norm"] = np.nan
    return df


def make_video_summary(df: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [
        "model_name", "actual_label", "predicted_label", "target_label",
        "frames_mode", "split", "prediction_correct",
    ]
    meta_cols = [c for c in meta_cols if c in df.columns]

    mean_cols = [
        "pain_specific_area_norm_score",
        "disgust_specific_area_norm_score",
        "shared_area_norm_score",
        "expected_specific_area_norm_score",
        "alternative_specific_area_norm_score",
        "expected_minus_alternative_area_norm",
    ] + [f"roi_area_norm__{r}" for r in ROI_NAMES]

    agg = {c: "first" for c in meta_cols} | {c: "mean" for c in mean_cols}
    video_df = df.groupby("video_id", as_index=False).agg(agg)

    counts = pd.crosstab(df["video_id"], df["top_roi_area_norm"]).add_prefix("top_area_norm_roi_count__")
    counts = counts.reset_index()
    for roi in ROI_NAMES:
        col = f"top_area_norm_roi_count__{roi}"
        if col not in counts.columns:
            counts[col] = 0
    video_df = video_df.merge(counts, on="video_id", how="left").fillna(0)
    return video_df


def summarize(name: str, value: str, sub: pd.DataFrame) -> dict:
    row = {"group_name": name, "group_value": value, "n_videos": len(sub)}
    if len(sub) == 0:
        return row

    delta = sub["expected_minus_alternative_area_norm"]
    row |= {
        "n_correct": int(sub["prediction_correct"].sum()) if "prediction_correct" in sub else np.nan,
        "percent_correct": float(sub["prediction_correct"].mean() * 100) if "prediction_correct" in sub else np.nan,
        "expected_minus_alternative_area_norm_mean": float(delta.mean()),
        "expected_minus_alternative_area_norm_median": float(delta.median()),
        "expected_minus_alternative_area_norm_std": float(delta.std(ddof=1)) if len(sub) > 1 else np.nan,
        "n_expected_gt_alternative_area_norm": int((delta > 0).sum()),
        "percent_expected_gt_alternative_area_norm": float((delta > 0).mean() * 100),
        "pain_specific_area_norm_score_mean": float(sub["pain_specific_area_norm_score"].mean()),
        "disgust_specific_area_norm_score_mean": float(sub["disgust_specific_area_norm_score"].mean()),
        "shared_area_norm_score_mean": float(sub["shared_area_norm_score"].mean()),
    }
    for roi in ROI_NAMES:
        row[f"roi_area_norm__{roi}_mean"] = float(sub[f"roi_area_norm__{roi}"].mean())
    return row


def make_summary(video_df: pd.DataFrame) -> pd.DataFrame:
    rows = [summarize("all", "all", video_df)]

    if "prediction_correct" in video_df.columns:
        for v in [True, False]:
            rows.append(summarize("prediction_correct", str(v).lower(), video_df[video_df["prediction_correct"] == v]))

    for col in ["target_label", "actual_label"]:
        if col in video_df.columns:
            for label in ["pain", "disgust"]:
                rows.append(summarize(col, label, video_df[video_df[col] == label]))

    if {"actual_label", "prediction_correct"}.issubset(video_df.columns):
        for label in ["pain", "disgust"]:
            for v in [True, False]:
                sub = video_df[(video_df["actual_label"] == label) & (video_df["prediction_correct"] == v)]
                rows.append(summarize("actual_label_x_correct", f"{label} | correct={str(v).lower()}", sub))

    return pd.DataFrame(rows)


def roi_area_info() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "roi": roi,
            "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
            "area_fraction_of_frame": ROI_AREAS[roi],
            "formula": "roi_area_norm = roi_fraction / area_fraction_of_frame",
        }
        for roi, box in ROI_BOXES.items()
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_xlsx", required=True, type=Path)
    parser.add_argument("--out_xlsx", type=Path, default=None)
    parser.add_argument("--include_frame_level", action="store_true")
    args = parser.parse_args()

    in_xlsx = args.in_xlsx
    out_xlsx = args.out_xlsx or in_xlsx.with_name(f"{in_xlsx.stem}_area_normalized.xlsx")

    frame_df = pd.read_excel(in_xlsx, sheet_name="frame_level")
    frame_norm = add_area_norm(frame_df)
    video_norm = make_video_summary(frame_norm)
    summary_norm = make_summary(video_norm)

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        roi_area_info().to_excel(writer, sheet_name="roi_area_info", index=False)
        summary_norm.to_excel(writer, sheet_name="area_norm_summary", index=False)
        video_norm.to_excel(writer, sheet_name="area_norm_video_summary", index=False)
        if args.include_frame_level:
            frame_norm.to_excel(writer, sheet_name="area_norm_frame_level", index=False)

    print(f"[OK] wrote: {out_xlsx}")


if __name__ == "__main__":
    main()
