#!/usr/bin/env python3
"""
Descriptive analysis of AU annotation timelines for pain and disgust videos.

The main analysis is restricted to theoretically relevant AUs.
An additional compact overview describes the occurrence of all annotated AUs.

The complete annotated dataset is always analyzed as "all_annotated".
Optional subsets, such as Fold 00, are added through the command line and
processed with exactly the same analysis logic.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd


# Allow absolute project imports when the script is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.frame_indexing import (
    label_from_filename,
    video_id_from_path,
)


# Configuration and constants
TIMELINE_RE = re.compile(
    r"([A-Za-z]+\d+)_(\d+)_timeline\.csv$",
    re.IGNORECASE,
)

AU_COLUMN_RE = re.compile(
    r"^AU\.\d+$",
    re.IGNORECASE,
)

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
}

RELEVANT_AUS = [
    f"AU.{number:02d}"
    for number in [4, 6, 7, 9, 10, 15, 16, 17, 25, 26, 43]
]


def core_id(video_id: str) -> str:
    """Extract the coded video ID (e.g. SUB000002_004)."""
    return "_".join(str(video_id).split("_")[:2])


def au_sort_key(au: str) -> int:
    """Return the numeric AU identifier for natural sorting."""
    return int(au.split(".")[1])


def get_au_columns(columns) -> list[str]:
    """Find and numerically sort all AU columns."""
    return sorted(
        [
            str(column)
            for column in columns
            if AU_COLUMN_RE.fullmatch(str(column))
        ],
        key=au_sort_key,
    )


# --- WIEDERVERWENDBARE HILFSFUNKTIONEN FÜR DIE AGGREGATION ---

def _melt_and_enrich(df: pd.DataFrame, au_cols: list[str], id_vars: list[str]) -> pd.DataFrame:
    """Melts the dataframe and precomputes activity states."""
    melted = df.melt(
        id_vars=id_vars,
        value_vars=au_cols,
        var_name="au",
        value_name="intensity",
    )
    melted["active"] = melted["intensity"].gt(0)
    melted["active_intensity"] = melted["intensity"].where(melted["active"])
    return melted


def _compute_level_metrics(melted: pd.DataFrame, groupby_keys: list[str], level: str) -> pd.DataFrame:
    """
    Computes level-specific (video or participant) metrics dynamically.
    level can be 'video' or 'participant'.
    """
    entity_col = "video_id" if level == "video" else "participant"
    
    # First get maximum intensity per entity
    entity_active = (
        melted.groupby(groupby_keys + [entity_col], as_index=False)["intensity"]
        .max()
    )
    entity_active["active"] = entity_active["intensity"].gt(0)
    
    # Aggregate to target level
    return (
        entity_active.groupby(groupby_keys, as_index=False)
        .agg(
            **{
                f"total_{level}s": (entity_col, "nunique"),
                f"active_{level}s": ("active", "sum"),
                f"active_{level}_fraction": ("active", "mean"),
            }
        )
    )


# --- PIPELINE FUNKTIONEN ---

def iter_video_directories(frames_root: Path):
    """Yield video directories avoiding recursive scanning of individual frames."""
    split_dirs = sorted(p for p in frames_root.iterdir() if p.is_dir() and not p.name.startswith("."))
    for sd in split_dirs:
        part_dirs = sorted(p for p in sd.iterdir() if p.is_dir() and not p.name.startswith("."))
        for pd_dir in part_dirs:
            yield from sorted(p for p in pd_dir.iterdir() if p.is_dir() and not p.name.startswith("."))


def first_frame(video_directory: Path) -> Path | None:
    """Return one frame from a video directory."""
    return next(
        (p for p in video_directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        None,
    )


def build_label_map(frames_root: Path) -> dict[str, str]:
    """Map coded video IDs to pain or disgust."""
    if not frames_root.exists():
        raise FileNotFoundError(f"Frames root does not exist: {frames_root}")

    label_map: dict[str, str] = {}
    scanned_videos = 0

    for video_directory in iter_video_directories(frames_root):
        scanned_videos += 1
        frame_path = first_frame(video_directory)
        if frame_path is None:
            continue

        project_label = label_from_filename(str(frame_path))
        if project_label not in {"pain", "ekel"}:
            continue

        normalized_label = "disgust" if project_label == "ekel" else "pain"
        coded_video_id = core_id(video_id_from_path(str(frame_path)))

        previous_label = label_map.get(coded_video_id)
        if previous_label is not None and previous_label != normalized_label:
            raise ValueError(f"Conflicting labels for {coded_video_id}: {previous_label} vs {normalized_label}")

        label_map[coded_video_id] = normalized_label

        if scanned_videos % 250 == 0:
            print(f"   scanned: {scanned_videos} | mapped: {len(label_map)}", flush=True)

    if not label_map:
        raise RuntimeError(f"No pain/disgust videos mapped under {frames_root}")

    print(f"   scanned: {scanned_videos} | mapped: {len(label_map)}", flush=True)
    return label_map


def load_and_clean_data(
    au_root: Path,
    label_map: dict[str, str],
    t_start: float,
    t_end: float,
) -> pd.DataFrame:
    """Read all AU timelines, validate schema and filter time window."""
    if not au_root.exists():
        raise FileNotFoundError(f"AU root does not exist: {au_root}")

    timeline_paths = sorted(au_root.rglob("*_timeline.csv"))
    if not timeline_paths:
        raise ValueError(f"No timeline CSV files found under {au_root}")

    all_frames: list[pd.DataFrame] = []
    expected_au_columns: list[str] | None = None
    included_timelines = skipped_unknown = skipped_filename = 0

    for index, path in enumerate(timeline_paths, start=1):
        match = TIMELINE_RE.search(path.name)
        if match is None:
            skipped_filename += 1
            continue

        participant, segment = match.groups()
        video_id = f"{participant}_{segment}"
        label = label_map.get(video_id)

        if label is None:
            skipped_unknown += 1
            continue

        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        df.columns = [str(col).strip().strip('"') for col in df.columns]
        all_au_cols = get_au_columns(df.columns)

        if not all_au_cols:
            raise ValueError(f"{path.name}: no AU columns found")

        missing_relevant = sorted(set(RELEVANT_AUS) - set(all_au_cols))
        if missing_relevant:
            raise ValueError(f"{path.name}: missing relevant AU columns: {missing_relevant}")

        if expected_au_columns is None:
            expected_au_columns = all_au_cols
        elif all_au_cols != expected_au_columns:
            missing = sorted(set(expected_au_columns) - set(all_au_cols), key=au_sort_key)
            additional = sorted(set(all_au_cols) - set(expected_au_columns), key=au_sort_key)
            raise ValueError(f"{path.name}: inconsistent schema. Missing: {missing}; Added: {additional}")

        numeric_cols = ["time", *all_au_cols]
        df_numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

        if df_numeric.isna().any().any() or (df_numeric[all_au_cols] < 0).any().any():
            raise ValueError(f"{path.name}: invalid or negative values found")

        df_filtered = df_numeric[df_numeric["time"].between(t_start, t_end, inclusive="both")].copy()
        if df_filtered.empty:
            raise ValueError(f"{path.name}: empty in time window {t_start}-{t_end}s")

        df_filtered["participant"] = participant
        df_filtered["video_id"] = video_id
        df_filtered["label"] = label
        all_frames.append(df_filtered)
        included_timelines += 1

        if index % 50 == 0:
            print(f"   processed: {index}/{len(timeline_paths)} | included: {included_timelines}", flush=True)

    print(f"   included: {included_timelines} | skipped (label): {skipped_unknown} | skipped (name): {skipped_filename}")
    return pd.concat(all_frames, ignore_index=True)


def load_subset_ids(path: Path) -> set[str]:
    """Read coded video IDs from a prediction JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Subset file does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key in ("samples", "predictions", "test_predictions", "results"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise ValueError(f"No prediction list found in {path}")

    subset_ids = {core_id(str(row["video_id"])) for row in data if isinstance(row, dict) and row.get("video_id")}
    if not subset_ids:
        raise ValueError(f"No video_id entries found in {path}")

    return subset_ids


def add_cohorts(df: pd.DataFrame, subset_specs: list[str]) -> pd.DataFrame:
    """Add the complete dataset and optional subsets as cohorts."""
    tables = [df.assign(cohort="all_annotated")]
    used_names = {"all_annotated"}

    for spec in subset_specs:
        if "=" not in spec:
            raise ValueError("--subset must use NAME=PATH")

        name, path_str = spec.split("=", maxsplit=1)
        name = name.strip()
        subset_path = Path(path_str.strip())

        if not name or name in used_names:
            raise ValueError(f"Invalid or duplicate cohort name: '{name}'")

        subset_ids = load_subset_ids(subset_path)
        subset_df = df[df["video_id"].isin(subset_ids)].copy()

        if subset_df.empty:
            raise ValueError(f"Subset '{name}' contains no matching videos")

        tables.append(subset_df.assign(cohort=name))
        used_names.add(name)
        print(f"   cohort '{name}': {subset_df['video_id'].nunique()} videos", flush=True)

    return pd.concat(tables, ignore_index=True)


def create_dataset_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Create a compact sample overview for each cohort and class."""
    return (
        df.groupby(["cohort", "label"], as_index=False)
        .agg(
            participants=("participant", "nunique"),
            videos=("video_id", "nunique"),
            frames=("video_id", "size"),
        )
    )


def analyze_aus(df: pd.DataFrame, au_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Calculate frame/video metrics and pain-disgust contrasts for the given AUs."""
    groupby_keys = ["cohort", "label", "au"]
    
    # 1. Melt and Enrich
    melted = _melt_and_enrich(df, au_columns, ["cohort", "participant", "video_id", "label"])

    # 2. Frame-level Metrics
    frame_metrics = (
        melted.groupby(groupby_keys, as_index=False)
        .agg(
            total_frames=("intensity", "size"),
            active_frames=("active", "sum"),
            active_frame_fraction=("active", "mean"),
            mean_intensity_overall=("intensity", "mean"),
            mean_intensity_active=("active_intensity", "mean"),
            median_intensity_active=("active_intensity", "median"),
            std_intensity_active=("active_intensity", "std"),
            max_intensity=("intensity", "max"),
        )
    )

    # 3. Video-level Metrics (Reuses our helper!)
    video_metrics = _compute_level_metrics(melted, groupby_keys, "video")

    # 4. Contrasts Calculation
    contrast_source = frame_metrics.merge(video_metrics, on=groupby_keys, how="left")
    contrast_metrics = [
        "active_frame_fraction",
        "active_video_fraction",
        "mean_intensity_overall",
        "mean_intensity_active",
        "median_intensity_active",
    ]

    contrasts = contrast_source.pivot(
        index=["cohort", "au"],
        columns="label",
        values=contrast_metrics,
    )
    contrasts.columns = [f"{metric}_{label}" for metric, label in contrasts.columns]
    contrasts = contrasts.reset_index()

    for metric in contrast_metrics:
        pain_col, disgust_col = f"{metric}_pain", f"{metric}_disgust"
        if pain_col in contrasts.columns and disgust_col in contrasts.columns:
            contrasts[f"{metric}_pain_minus_disgust"] = contrasts[pain_col] - contrasts[disgust_col]

    return frame_metrics, video_metrics, contrasts


def create_scale_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Audit the observed coding scale of every annotated AU."""
    rows = []
    for au in get_au_columns(df.columns):
        values = sorted(df[au].dropna().unique().tolist())
        value_set = set(values)

        if value_set <= {0}:
            coding = "all_zero"
        elif value_set <= {0, 1}:
            coding = "binary_0_1"
        elif value_set <= {0, 1, 2, 3, 4, 5}:
            coding = "ordinal_0_5"
        else:
            coding = "unexpected"

        rows.append({
            "au": au,
            "observed_coding": coding,
            "min_value": min(values) if values else None,
            "max_value": max(values) if values else None,
            "unique_values": ", ".join(map(str, values)),
        })
    return pd.DataFrame(rows)


def create_all_au_overview(df: pd.DataFrame, scale_audit: pd.DataFrame) -> pd.DataFrame:
    """Create a dataset-wide overview for ALL annotated AUs."""
    au_columns = get_au_columns(df.columns)
    
    # 1. Melt and Enrich
    melted = _melt_and_enrich(df, au_columns, ["participant", "video_id", "label"])

    # 2. Frame-level Metrics
    frame_metrics = (
        melted.groupby("au", as_index=False)
        .agg(
            total_frames=("intensity", "size"),
            active_frames=("active", "sum"),
            active_frame_fraction=("active", "mean"),
            mean_intensity_overall=("intensity", "mean"),
            mean_intensity_active=("active_intensity", "mean"),
            max_intensity=("intensity", "max"),
        )
    )

    # 3. Video & Participant Metrics (Reuses our helpers!)
    video_metrics = _compute_level_metrics(melted, ["au"], "video")
    participant_metrics = _compute_level_metrics(melted, ["au"], "participant")

    # 4. Merge Everything
    overview = (
        frame_metrics
        .merge(video_metrics, on="au", how="left")
        .merge(participant_metrics, on="au", how="left")
        .merge(scale_audit[["au", "observed_coding"]], on="au", how="left")
    )

    # Convert fractions to percentages
    overview["relevant_for_main_analysis"] = overview["au"].isin(RELEVANT_AUS)
    for lvl in ["frame", "video", "participant"]:
        overview[f"active_{lvl}_percent"] = overview[f"active_{lvl}_fraction"] * 100

    overview = overview[[
        "au", "relevant_for_main_analysis", "observed_coding",
        "total_participants", "active_participants", "active_participant_percent",
        "total_videos", "active_videos", "active_video_percent",
        "total_frames", "active_frames", "active_frame_percent",
        "mean_intensity_overall", "mean_intensity_active", "max_intensity",
    ]]

    return overview.sort_values("au", key=lambda x: x.map(au_sort_key))


def write_results(
    out_dir: Path,
    dataset_overview: pd.DataFrame,
    frame_metrics: pd.DataFrame,
    video_metrics: pd.DataFrame,
    contrasts: pd.DataFrame,
    all_au_overview: pd.DataFrame,
    scale_audit: pd.DataFrame,
    all_au_frame_metrics: pd.DataFrame,
    all_au_video_metrics: pd.DataFrame,
    all_au_contrasts: pd.DataFrame,
) -> Path:
    """Write all result tables to one Excel workbook."""
    out_dir.mkdir(parents=True, exist_ok=True)
    excel_path = out_dir / "descriptive_au_analysis.xlsx"

    tables = {
        "Dataset_Overview": dataset_overview,
        "Frame_Metrics": frame_metrics,
        "Video_Metrics": video_metrics,
        "Class_Contrasts": contrasts,
        "All_AU_Overview": all_au_overview,
        "All_AU_Frame_Metrics": all_au_frame_metrics,
        "All_AU_Video_Metrics": all_au_video_metrics,
        "All_AU_Contrasts": all_au_contrasts,
        "Scale_Audit": scale_audit,
    }

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        for sheet_name, table in tables.items():
            table.to_excel(writer, sheet_name=sheet_name, index=False)
            worksheet = writer.sheets[sheet_name]
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions

    contrasts.to_csv(out_dir / "au_contrasts.csv", index=False)
    return excel_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Descriptive AU analysis for pain and disgust videos.")
    parser.add_argument("--au-root", type=Path, required=True, help="Folder with *_timeline.csv files")
    parser.add_argument("--frames-root", type=Path, required=True, help="Folder with extracted face frames")
    parser.add_argument("--subset", action="append", default=[], metavar="NAME=PATH", help="Optional cohort. May be used multiple times.")
    parser.add_argument("--out-dir", type=Path, default=Path("./output"), help="Output directory")
    parser.add_argument("--t-start", type=float, default=1.5, help="Start of analysis window in seconds")
    parser.add_argument("--t-end", type=float, default=8.5, help="End of analysis window in seconds")
    return parser.parse_args()


def main() -> None:
    """Run the complete AU analysis."""
    args = parse_args()
    if args.t_start >= args.t_end:
        raise ValueError("--t-start must be smaller than --t-end")

    print("create label map table", flush=True)
    label_map = build_label_map(args.frames_root)

    print("read files and filter time window", flush=True)
    raw_df = load_and_clean_data(
        au_root=args.au_root,
        label_map=label_map,
        t_start=args.t_start,
        t_end=args.t_end,
    )

    print("split data into cohorts", flush=True)
    analysis_df = add_cohorts(raw_df, args.subset)

    print("create dataset overview", flush=True)
    dataset_overview = create_dataset_overview(analysis_df)

    print("calculate aggregations and contrasts", flush=True)
    frame_metrics, video_metrics, contrasts = analyze_aus(analysis_df, RELEVANT_AUS)

    print("calculate aggregations and contrasts for all AUs", flush=True)
    all_au_frame_metrics, all_au_video_metrics, all_au_contrasts = analyze_aus(
        analysis_df, get_au_columns(analysis_df.columns)
    )

    print("scale audit", flush=True)
    scale_audit = create_scale_audit(raw_df)

    print("create all-AU overview", flush=True)
    all_au_overview = create_all_au_overview(raw_df, scale_audit)

    print("write results", flush=True)
    excel_path = write_results(
        out_dir=args.out_dir,
        dataset_overview=dataset_overview,
        frame_metrics=frame_metrics,
        video_metrics=video_metrics,
        contrasts=contrasts,
        all_au_overview=all_au_overview,
        scale_audit=scale_audit,
        all_au_frame_metrics=all_au_frame_metrics,
        all_au_video_metrics=all_au_video_metrics,
        all_au_contrasts=all_au_contrasts,
    )

    cohorts = ", ".join(sorted(analysis_df["cohort"].unique()))
    print(f"Done. Cohorts: {cohorts}", flush=True)
    print(f"Excel: {excel_path}", flush=True)
    print(f"Contrasts CSV: {args.out_dir / 'au_contrasts.csv'}", flush=True)


if __name__ == "__main__":
    main()