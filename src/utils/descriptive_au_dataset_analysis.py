#!/usr/bin/env python3
"""
Descriptive analysis of Action Unit (AU) annotations in the PFR dataset.

The script summarizes AU activity at frame and video level for pain and disgust.
It supports additional subsets such as Fold 00, checks that all required AU columns
are present, and reports the observed intensity scale for each AU.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Allow absolute project imports when this script is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.frame_indexing import (
    label_from_filename,
    video_id_from_path,
)


# AU annotation file format and AUs used in the thesis analysis.
TIMELINE_RE = re.compile(r"([A-Za-z]+\d+)_(\d+)_timeline\.csv$", re.IGNORECASE)
RELEVANT_AUS = [f"AU.{i:02d}" for i in [4, 6, 7, 9, 10, 15, 16, 17, 25, 26, 43]]


def core_id(video_id: str) -> str:
    """Return the participant and segment ID, e.g. SUB000002_004."""
    return "_".join(video_id.split("_")[:2])


def build_label_map(frames_root: Path) -> dict[str, str]:
    """
    Map each participant-segment ID to its class label.

    The label is inferred from one frame filename per video directory using
    the same filename parsing logic as the rest of the project.
    """
    label_map: dict[str, str] = {}

    for root, dirnames, filenames in os.walk(frames_root):
        frame_name = next(
            (
                name
                for name in filenames
                if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"}
            ),
            None,
        )

        if frame_name is None:
            continue

        frame_path = Path(root) / frame_name
        label = label_from_filename(str(frame_path))

        if label not in {"pain", "ekel"}:
            dirnames[:] = []
            continue

        video_id = video_id_from_path(str(frame_path))
        coded_id = core_id(video_id)
        normalized_label = "disgust" if label == "ekel" else "pain"

        previous = label_map.get(coded_id)
        if previous is not None and previous != normalized_label:
            raise ValueError(
                f"Conflicting labels for {coded_id}: "
                f"{previous} and {normalized_label}"
            )

        label_map[coded_id] = normalized_label

        # A video directory has already been identified, so subdirectories
        # do not need to be searched.
        dirnames[:] = []

    return label_map


def load_and_clean_data(
    au_root: Path,
    label_map: dict[str, str],
    t_start: float,
    t_end: float,
) -> pd.DataFrame:
    """
    Load AU timeline files, validate their schema, and keep the analysis window.
    """
    all_frames = []

    for path in au_root.rglob("*_timeline.csv"):
        match = TIMELINE_RE.search(path.name)
        if not match:
            continue

        participant, segment = match.groups()
        video_id = f"{participant}_{segment}"
        label = label_map.get(video_id, "unknown")

        if label == "unknown":
            continue

        # AU timeline files use semicolons as separators.
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        df.columns = [col.strip().strip('"') for col in df.columns]

        # Require the timestamp and all AUs used in the analysis.
        required_columns = ["time", *RELEVANT_AUS]
        missing = sorted(set(required_columns) - set(df.columns))

        if missing:
            raise ValueError(f"{path.name}: Missing columns: {missing}")

        df_subset = df[required_columns].apply(pd.to_numeric, errors="coerce")

        if df_subset.isna().any().any():
            raise ValueError(f"{path.name}: Non-numeric or missing values")

        # Keep only annotations within the stimulus-response window.
        df_filtered = df_subset[
            (df_subset["time"] >= t_start)
            & (df_subset["time"] <= t_end)
        ].copy()

        df_filtered["participant"] = participant
        df_filtered["video_id"] = video_id
        df_filtered["label"] = label

        all_frames.append(df_filtered)

    if not all_frames:
        raise ValueError(f"No matching AU timelines found under {au_root}.")

    return pd.concat(all_frames, ignore_index=True)


def load_subset_ids(path: Path) -> set[str]:
    """
    Read video IDs from a prediction file, e.g. test_predictions.json.

    Only the participant-segment core ID is retained so that it can be matched
    to the corresponding AU timeline.
    """
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key in ("samples", "predictions", "test_predictions", "results"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError(f"No prediction list found in {path}")

    return {
        core_id(str(row["video_id"]))
        for row in data
        if isinstance(row, dict) and row.get("video_id")
    }


def add_cohorts(
    df: pd.DataFrame,
    subset_specs: list[str],
) -> pd.DataFrame:
    """
    Add analysis cohorts.

    The complete AU-annotated dataset is always included as 'all_annotated'.
    Additional subsets can be supplied as NAME=PATH, for example Fold 00.
    """
    tables = [df.assign(cohort="all_annotated")]

    for specification in subset_specs:
        if "=" not in specification:
            raise ValueError(
                "--subset must use NAME=PATH, "
                "e.g. fold00=/path/to/test_predictions.json"
            )

        name, path_string = specification.split("=", maxsplit=1)
        subset_ids = load_subset_ids(Path(path_string))

        subset_df = df[df["video_id"].isin(subset_ids)].copy()

        if subset_df.empty:
            raise ValueError(
                f"Subset '{name}' contains no matching AU videos"
            )

        tables.append(subset_df.assign(cohort=name))

    return pd.concat(tables, ignore_index=True)


def analyze_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compute frame-level, video-level, class-contrast, and scale summaries.

    The AU columns are first converted to long format so that the same
    aggregation logic can be applied to every AU.
    """
    melted = df.melt(
        id_vars=["cohort", "participant", "video_id", "label"],
        value_vars=RELEVANT_AUS,
        var_name="au",
        value_name="intensity",
    )

    group_columns = ["cohort", "label", "au"]

    # Frame-level AU activity and intensity.
    frame_metrics = (
        melted.groupby(group_columns)
        .agg(
            total_frames=("intensity", "size"),
            active_frames=("intensity", lambda values: values.gt(0).sum()),
            active_frame_fraction=(
                "intensity",
                lambda values: values.gt(0).mean(),
            ),
            mean_intensity_overall=("intensity", "mean"),
            mean_intensity_active=(
                "intensity",
                lambda values: (
                    values[values.gt(0)].mean()
                    if values.gt(0).any()
                    else np.nan
                ),
            ),
            median_intensity_active=(
                "intensity",
                lambda values: (
                    values[values.gt(0)].median()
                    if values.gt(0).any()
                    else np.nan
                ),
            ),
            max_intensity=("intensity", "max"),
        )
        .reset_index()
    )

    # Video-level AU occurrence: an AU is active for a video if its maximum
    # intensity across the analyzed frames is greater than zero.
    video_active = melted.groupby(
        ["cohort", "label", "au", "video_id"],
        as_index=False,
    )["intensity"].max()

    video_active["active"] = video_active["intensity"].gt(0)

    video_metrics = (
        video_active.groupby(group_columns)
        .agg(
            total_videos=("video_id", "nunique"),
            active_videos=("active", "sum"),
            active_video_fraction=("active", "mean"),
        )
        .reset_index()
    )

    # Put pain and disgust metrics side by side for direct class comparison.
    contrasts = frame_metrics.pivot(
        index=["cohort", "au"],
        columns="label",
        values=[
            "active_frame_fraction",
            "mean_intensity_active",
            "median_intensity_active",
        ],
    )

    contrasts.columns = [
        f"{metric}_{label}"
        for metric, label in contrasts.columns
    ]
    contrasts = contrasts.reset_index()

    # Report the observed values for each AU to identify whether annotations
    # behave as binary or ordinal intensity measurements.
    scale_audit = (
        melted.groupby(["cohort", "au"])["intensity"]
        .apply(lambda x: sorted(x.unique().tolist()))
        .reset_index(name="unique_values")
    )

    scale_audit["num_unique_values"] = scale_audit["unique_values"].apply(len)
    scale_audit["min_value"] = scale_audit["unique_values"].apply(
        lambda vals: vals[0] if vals else np.nan
    )
    scale_audit["max_value"] = scale_audit["unique_values"].apply(
        lambda vals: vals[-1] if vals else np.nan
    )
    scale_audit["unique_values_str"] = scale_audit["unique_values"].apply(
        lambda vals: ", ".join(map(str, vals[:15]))
        + ("..." if len(vals) > 15 else "")
    )
    scale_audit = scale_audit.drop(columns=["unique_values"])

    return frame_metrics, video_metrics, contrasts, scale_audit


def main():
    parser = argparse.ArgumentParser(
        description="Descriptive analysis of Action Unit annotations."
    )
    parser.add_argument(
        "--au-root",
        type=Path,
        required=True,
        help="Directory containing the *_timeline.csv AU annotation files",
    )
    parser.add_argument(
        "--frames-root",
        type=Path,
        required=True,
        help="Directory containing the extracted face frames",
    )
    parser.add_argument(
        "--subset",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=(
            "Optional additional cohort, e.g. "
            "fold00=path/to/test_predictions.json. "
            "Can be specified multiple times."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("./output"),
        help="Output directory",
    )
    parser.add_argument(
        "--t-start",
        type=float,
        default=1.5,
        help="Start of the stimulus-response window in seconds",
    )
    parser.add_argument(
        "--t-end",
        type=float,
        default=8.5,
        help="End of the stimulus-response window in seconds",
    )

    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Building video label map...")
    label_map = build_label_map(args.frames_root)
    print(f"[INFO] Mapped {len(label_map)} videos.")

    print("[INFO] Loading AU annotations and filtering the time window...")
    raw_df = load_and_clean_data(
        au_root=args.au_root,
        label_map=label_map,
        t_start=args.t_start,
        t_end=args.t_end,
    )

    print("[INFO] Preparing analysis cohorts...")
    analysis_df = add_cohorts(raw_df, args.subset)

    print("[INFO] Computing AU summaries and class contrasts...")
    frames, videos, contrasts, scale_audit = analyze_data(analysis_df)

    # Save the four analysis tables in one workbook.
    excel_path = args.out_dir / "descriptive_au_analysis.xlsx"
    with pd.ExcelWriter(excel_path) as writer:
        frames.to_excel(writer, sheet_name="Frame_Metrics", index=False)
        videos.to_excel(writer, sheet_name="Video_Metrics", index=False)
        contrasts.to_excel(writer, sheet_name="Class_Contrasts", index=False)
        scale_audit.to_excel(writer, sheet_name="Scale_Audit", index=False)

    contrasts.to_csv(args.out_dir / "au_contrasts.csv", index=False)

    print(f"[OK] Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()