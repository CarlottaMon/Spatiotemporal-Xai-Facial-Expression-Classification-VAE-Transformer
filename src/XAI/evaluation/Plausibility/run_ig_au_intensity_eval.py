#!/usr/bin/env python3
"""Temporal plausibility evaluation by aligning IG frame scores with AU annotations."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from dataclasses import asdict, dataclass
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


EPS = 1e-8
AU_STEP = 0.04
LOW_SUPPORT_THRESHOLD = 0.05

# AU sets used for the temporal plausibility evaluation.
# Class-specific AUs are used to create a clearer pain/disgust contrast.
# AU9/AU10 are treated as shared because they are relevant for both pain and disgust.
#
# pain_specific: brow_upper_face + eyes
# disgust_specific: lower_mouth_chin
# shared: nose_upper_lip
PAIN_SPECIFIC_AUS = ["AU.04", "AU.06", "AU.07", "AU.43"]
DISGUST_SPECIFIC_AUS = ["AU.15", "AU.16", "AU.17", "AU.25", "AU.26"]
SHARED_AUS = ["AU.09", "AU.10"]

PAIN_AUS = PAIN_SPECIFIC_AUS + SHARED_AUS
DISGUST_AUS = DISGUST_SPECIFIC_AUS + SHARED_AUS

ALL_RELEVANT_AUS = sorted(set(PAIN_AUS + DISGUST_AUS))

AU_GROUPS = {
    "pain": PAIN_AUS,
    "disgust": DISGUST_AUS,
    "ekel": DISGUST_AUS,
    "pain_specific": PAIN_SPECIFIC_AUS,
    "disgust_specific": DISGUST_SPECIFIC_AUS,
    "shared": SHARED_AUS,
    "all_relevant": ALL_RELEVANT_AUS,
}

AU_GROUP_NAME = {
    **{au: "pain_specific" for au in PAIN_SPECIFIC_AUS},
    **{au: "shared_pain_disgust" for au in SHARED_AUS},
    **{au: "disgust_specific" for au in DISGUST_SPECIFIC_AUS},
}


@dataclass(frozen=True)
class AUCorrelation:
    au: str
    au_group: str
    pain_relevant: bool
    disgust_relevant: bool
    active: bool
    n_active_frames: int
    active_ratio: float
    low_support: bool
    max_intensity: float
    mean_intensity: float
    std_intensity: float
    rho: float | None
    p_value: float | None
    skipped_reason: str | None


def normalize_label(label: str) -> str:
    value = str(label).strip().lower()
    if value in {"0", "pain", "schmerz"}:
        return "pain"
    if value in {"1", "ekel", "disgust"}:
        return "disgust"
    raise ValueError(f"Unsupported label={label!r}. Use pain, ekel, disgust, 0, or 1.")


def normalize_label_value(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"0", "pain", "schmerz"}:
        return "pain"
    if text in {"1", "ekel", "disgust"}:
        return "disgust"
    return text if text else None


def prediction_correct(actual_label, predicted_label) -> bool | None:
    actual = normalize_label_value(actual_label)
    pred = normalize_label_value(predicted_label)
    if actual is None or pred is None:
        return None
    return actual == pred


def read_ig_temporal_metadata(ig_curve_path: str) -> dict:
    """
    Read prediction/explanation metadata from the IG temporal Excel.

    The IG-AU script receives the IG temporal Excel as input. The metadata sheet
    contains the model prediction and the target class that was explained.
    """
    path = str(ig_curve_path)

    if not path.endswith(".xlsx"):
        return {}

    try:
        df = pd.read_excel(path, sheet_name="metadata")
    except Exception:
        return {}

    if df.empty:
        return {}

    row = df.iloc[0].to_dict()

    return {
        "predicted_label": normalize_label_value(row.get("predicted_label")),
        "predicted_class": row.get("predicted_class"),
        "target_label": normalize_label_value(row.get("target_label")),
        "target_class": row.get("target_class"),
        "prob_pain": row.get("prob_pain"),
        "prob_ekel": row.get("prob_ekel"),
        "logit": row.get("logit"),
    }


def resolve_au_mode(
    au_mode: str,
    actual_label: str,
    predicted_label: str | None = None,
    target_label: str | None = None,
) -> str:
    if au_mode == "label":
        return normalize_label(actual_label)

    if au_mode in {"target", "target_label"}:
        if target_label is None:
            raise ValueError("au_mode='target' requires target_label metadata in the IG temporal Excel.")
        return normalize_label(target_label)

    if au_mode in {"pred", "predicted", "predicted_label"}:
        if predicted_label is None:
            raise ValueError("au_mode='predicted' requires predicted_label metadata in the IG temporal Excel.")
        return normalize_label(predicted_label)

    if au_mode == "ekel":
        return "disgust"

    if au_mode in {
        "pain",
        "disgust",
        "pain_specific",
        "disgust_specific",
        "shared",
        "all_relevant",
    }:
        return au_mode

    raise ValueError(f"Unsupported au_mode={au_mode!r}.")


def infer_video_id(ig_curve: str) -> str:
    stem = os.path.splitext(os.path.basename(ig_curve))[0]
    return stem.removesuffix("_ig_temporal")


def resolve_au_temporal_out_dir(out_dir: str) -> str:
    """
    Keep AU-temporal plausibility outputs separate from the general XAI outputs.

    If the provided out_dir already ends with 'au_temporal', it is used as-is.
    Otherwise, outputs are written to '<out_dir>/au_temporal'.
    """
    out_dir = os.path.abspath(out_dir)
    if os.path.basename(out_dir) == "au_temporal":
        return out_dir
    return os.path.join(out_dir, "au_temporal")


def load_au_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", quotechar='"')
    if len(df.columns) == 1:
        df = pd.read_csv(path)

    df.columns = [c.strip().strip('"') for c in df.columns]

    if "time" not in df.columns:
        raise ValueError(f"AU CSV must contain a 'time' column. Found: {list(df.columns)}")

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    au_cols = [c for c in df.columns if c.startswith("AU.")]
    if not au_cols:
        raise ValueError("AU CSV does not contain AU.* columns.")

    df[au_cols] = df[au_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df


def frame_path_to_timestamp(frame_path: str, fps: float) -> float | None:
    if not isinstance(frame_path, str) or not frame_path:
        return None

    stem = os.path.splitext(os.path.basename(frame_path))[0]
    match = re.search(r"(?:^|_)frame_?(\d+)", stem)

    if match:
        return int(match.group(1)) / fps

    matches = re.findall(r"(\d{4,})", stem)
    return int(matches[-1]) / fps if matches else None


def align_ig_to_au(
    ig_df: pd.DataFrame,
    au_df: pd.DataFrame,
    fps: float,
    t_start: float,
    t_end: float,
    au_step: float,
) -> pd.DataFrame:
    """Align each IG frame with the nearest AU annotation timestamp."""
    au_cols = [c for c in au_df.columns if c.startswith("AU.")]
    au_times = au_df["time"].to_numpy(dtype=float)
    n_frames = len(ig_df)
    rows = []

    for _, ig_row in ig_df.iterrows():
        frame_pos = int(ig_row["frame_position"])
        frame_path = str(ig_row.get("frame_path", ""))
        t_raw = frame_path_to_timestamp(frame_path, fps)

        if t_raw is None:
            # Use sequence position only if the source-frame timestamp cannot be recovered.
            t_raw = t_start + (frame_pos - 1) * (t_end - t_start) / max(n_frames - 1, 1)

        # Map the frame timestamp to the AU annotation grid.
        t_au = round(round(t_raw / au_step) * au_step, 4)
        diff = np.abs(au_times - t_au)
        au_row = None

        if len(diff):
            nearest = int(np.argmin(diff))
            if diff[nearest] <= au_step / 2 + EPS:
                au_row = au_df.iloc[nearest]

        out = {
            "frame_position": frame_pos,
            "frame_index_0based": frame_pos - 1,
            "frame_path": frame_path,
            "ig_score": float(ig_row["ig_score"]),
            "t_raw_s": round(float(t_raw), 4),
            "t_au_s": t_au,
            "au_match_found": au_row is not None,
        }

        active = []
        for au in au_cols:
            value = float(au_row.get(au, 0.0)) if au_row is not None else np.nan
            out[au] = value
            if not pd.isna(value) and value > 0:
                active.append(f"{au}={value:g}")

        out["active_aus"] = "|".join(active)
        rows.append(out)

    return pd.DataFrame(rows)


def safe_spearman(x: Iterable[float], y: Iterable[float]) -> tuple[float | None, float | None, str | None]:
    """Compute Spearman correlation and return a reason if it is undefined."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
    x_arr, y_arr = x_arr[valid], y_arr[valid]

    if len(x_arr) < 2:
        return None, None, "too_few_valid_points"
    if np.std(x_arr) <= EPS:
        return None, None, "constant_x"
    if np.std(y_arr) <= EPS:
        return None, None, "constant_y"

    rho, p_value = spearmanr(x_arr, y_arr)

    if math.isnan(float(rho)):
        return None, None, "spearman_nan"

    return float(rho), float(p_value), None


def topk_overlap(a: pd.Series, b: pd.Series, k: int) -> dict:
    """
    Compare top-k IG frames with top-k AU frames.

    AU frames with value <= 0 are not considered valid AU candidates.
    If all AU values are zero, the overlap is not meaningful and is returned as None.
    This avoids artificial overlap caused by ties among all-zero AU values.
    """
    k = min(int(k), len(a), len(b))

    if k <= 0:
        return {
            "k": 0,
            "n_overlap": None,
            "overlap_ratio": None,
            "top_ig_frame_positions": [],
            "top_au_frame_positions": [],
            "overlap_frame_positions": [],
            "n_positive_au_frames": 0,
            "effective_k_au": 0,
            "skipped_reason": "empty_input",
        }

    a_num = pd.to_numeric(a, errors="coerce")
    b_num = pd.to_numeric(b, errors="coerce").fillna(0.0)

    # Top IG frames are selected from all valid IG frames.
    top_ig = set(a_num.nlargest(k).index.tolist())

    # Only frames with positive AU activity are valid AU candidates.
    b_positive = b_num[b_num > 0]

    if b_positive.empty:
        return {
            "k": k,
            "n_overlap": None,
            "overlap_ratio": None,
            "top_ig_frame_positions": sorted((a.index.to_series().loc[list(top_ig)] + 1).astype(int).tolist()),
            "top_au_frame_positions": [],
            "overlap_frame_positions": [],
            "n_positive_au_frames": 0,
            "effective_k_au": 0,
            "skipped_reason": "no_positive_au_activity",
        }

    effective_k_au = min(k, len(b_positive))
    top_au = set(b_positive.nlargest(effective_k_au).index.tolist())
    overlap = sorted(top_ig & top_au)

    # Divide by k to measure the proportion of top-k IG frames that overlap 
    # with AU-active top frames.
    return {
        "k": k,
        "n_overlap": len(overlap),
        "overlap_ratio": len(overlap) / k,
        "top_ig_frame_positions": sorted((a.index.to_series().loc[list(top_ig)] + 1).astype(int).tolist()),
        "top_au_frame_positions": sorted((b.index.to_series().loc[list(top_au)] + 1).astype(int).tolist()),
        "overlap_frame_positions": sorted((a.index.to_series().loc[overlap] + 1).astype(int).tolist()),
        "n_positive_au_frames": int(len(b_positive)),
        "effective_k_au": int(effective_k_au),
        "skipped_reason": None,
    }


def au43_duration_check(au_df: pd.DataFrame, min_duration_s: float, au_step: float) -> dict:
    """Check the longest continuous AU43-active interval against a duration threshold."""
    if "AU.43" not in au_df.columns:
        return {
            "available": False,
            "longest_active_run_s": None,
            "has_run_at_least_min_duration": None,
        }

    values = au_df["AU.43"].to_numpy(dtype=float) > 0
    longest = 0
    current = 0

    for active in values:
        current = current + 1 if active else 0
        longest = max(longest, current)

    longest_s = float(longest * au_step)

    return {
        "available": True,
        "min_duration_s": float(min_duration_s),
        "longest_active_run_s": longest_s,
        "has_run_at_least_min_duration": bool(longest_s >= min_duration_s),
    }


def option_a(
    aligned_df: pd.DataFrame,
    selected_aus: list[str],
    t_start: float,
    t_end: float,
    topk: int,
) -> tuple[pd.DataFrame, dict]:
    """Compare IG with the combined activity of the selected AUs."""
    df = aligned_df.copy()

    present_aus = [au for au in selected_aus if au in df.columns]
    if not present_aus:
        raise ValueError(f"None of the selected AUs are present: {selected_aus}")

    au_values = df[present_aus].fillna(0.0)
    df["au_sum_selected"] = au_values.sum(axis=1)
    df["au_max_selected"] = au_values.max(axis=1)
    df["in_stimulus_response_window"] = (df["t_raw_s"] >= t_start) & (df["t_raw_s"] <= t_end)

    rho_sum, p_sum, skip_sum = safe_spearman(df["au_sum_selected"], df["ig_score"])

    inside = df[df["in_stimulus_response_window"]]
    outside = df[~df["in_stimulus_response_window"]]

    overlap_sum = topk_overlap(df["ig_score"], df["au_sum_selected"], k=topk)
    overlap_max = topk_overlap(df["ig_score"], df["au_max_selected"], k=topk)

    summary = {
        "selected_aus": present_aus,
        "A1_spearman_rho_au_sum_vs_ig": rho_sum,
        "A1_spearman_p_value_au_sum_vs_ig": p_sum,
        "A1_skipped_reason": skip_sum,
        "A1_mean_au_sum": float(df["au_sum_selected"].mean()),
        "A1_max_au_sum": float(df["au_sum_selected"].max()),
        "A1_n_frames_with_any_selected_au": int((df["au_sum_selected"] > 0).sum()),
        "A1_mean_ig_inside_window": float(inside["ig_score"].mean()) if len(inside) else None,
        "A1_mean_ig_outside_window": float(outside["ig_score"].mean()) if len(outside) else None,
        "A1_mean_au_sum_inside_window": float(inside["au_sum_selected"].mean()) if len(inside) else None,
        "A1_mean_au_sum_outside_window": float(outside["au_sum_selected"].mean()) if len(outside) else None,
        "A2_topk_overlap_ig_vs_au_sum": overlap_sum,
        "A2_topk_overlap_ig_vs_au_max": overlap_max,
    }

    return df, summary


def option_b(aligned_df: pd.DataFrame, selected_aus: list[str]) -> tuple[pd.DataFrame, dict]:
    """Compare IG with each selected AU separately."""
    rows: list[AUCorrelation] = []
    n_frames = len(aligned_df)

    for au in selected_aus:
        if au not in aligned_df.columns:
            rows.append(AUCorrelation(
                au=au,
                au_group=AU_GROUP_NAME.get(au, "unknown"),
                pain_relevant=au in PAIN_AUS,
                disgust_relevant=au in DISGUST_AUS,
                active=False,
                n_active_frames=0,
                active_ratio=0.0,
                low_support=False,
                max_intensity=0.0,
                mean_intensity=0.0,
                std_intensity=0.0,
                rho=None,
                p_value=None,
                skipped_reason="au_column_missing",
            ))
            continue

        values = np.nan_to_num(aligned_df[au].to_numpy(dtype=float), nan=0.0)
        n_active = int((values > 0).sum())
        active_ratio = n_active / max(n_frames, 1)
        active = n_active >= 1
        low_support = bool(active and active_ratio < LOW_SUPPORT_THRESHOLD)

        rho, p_value, skipped = None, None, "inactive"
        if active:
            rho, p_value, skipped = safe_spearman(values, aligned_df["ig_score"])

        rows.append(AUCorrelation(
            au=au,
            au_group=AU_GROUP_NAME.get(au, "unknown"),
            pain_relevant=au in PAIN_AUS,
            disgust_relevant=au in DISGUST_AUS,
            active=active,
            n_active_frames=n_active,
            active_ratio=float(active_ratio),
            low_support=low_support,
            max_intensity=float(values.max()) if len(values) else 0.0,
            mean_intensity=float(values.mean()) if len(values) else 0.0,
            std_intensity=float(values.std()) if len(values) else 0.0,
            rho=rho,
            p_value=p_value,
            skipped_reason=skipped,
        ))

    per_au = pd.DataFrame([asdict(r) for r in rows])
    valid = per_au[per_au["rho"].notna()].copy()
    valid = valid.sort_values("rho", ascending=False) if not valid.empty else valid

    summary = {
        "n_selected_aus": int(len(per_au)),
        "n_active_aus": int(per_au["active"].sum()),
        "n_valid_correlations": int(per_au["rho"].notna().sum()),
        "active_aus": per_au.loc[per_au["active"], "au"].tolist(),
        "low_support_aus": per_au.loc[per_au["low_support"], "au"].tolist(),
        "top_valid_aus_by_rho": valid.head(5).to_dict(orient="records") if not valid.empty else [],
    }

    return per_au, summary


def save_plots(df: pd.DataFrame, per_au: pd.DataFrame, out_dir: str, video_id: str, label: str) -> dict:
    paths = {}

    option_a_png = os.path.join(out_dir, f"{video_id}_ig_au_option_a.png")
    fig, ax1 = plt.subplots(figsize=(12, 4))
    x = df["frame_position"].to_numpy()

    ax1.plot(x, df["ig_score"].to_numpy(), marker="o", linewidth=1, label="Positive IG support")
    ax1.set_xlabel("Selected frame position")
    ax1.set_ylabel("Normalized positive IG support")

    ax2 = ax1.twinx()
    ax2.plot(x, df["au_sum_selected"].to_numpy(), marker="x", linewidth=1, label="AU sum")
    ax2.plot(x, df["au_max_selected"].to_numpy(), linestyle="--", linewidth=1, label="AU max")
    ax2.set_ylabel("AU intensity")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    ax1.set_title(f"IG and AU activity | {video_id} ({label})")

    fig.tight_layout()
    fig.savefig(option_a_png, dpi=200)
    plt.close(fig)
    paths["option_a_plot"] = os.path.abspath(option_a_png)

    valid = per_au[per_au["active"] & per_au["rho"].notna()].sort_values("rho", ascending=False)

    if not valid.empty:
        option_b_png = os.path.join(out_dir, f"{video_id}_ig_au_option_b.png")
        fig, ax = plt.subplots(figsize=(max(8, len(valid) * 0.7), 4))
        ax.bar(valid["au"].tolist(), valid["rho"].tolist())
        ax.axhline(0.0, linewidth=0.8)
        ax.set_ylabel("Spearman rho")
        ax.set_xlabel("Action Unit")
        ax.set_title(f"Single active AUs vs. IG | {video_id} ({label})")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(option_b_png, dpi=200)
        plt.close(fig)
        paths["option_b_plot"] = os.path.abspath(option_b_png)
    else:
        paths["option_b_plot"] = None

    return paths


def write_excel(
    path: str,
    readme: pd.DataFrame,
    aligned: pd.DataFrame,
    option_a_df: pd.DataFrame,
    per_au: pd.DataFrame,
) -> None:
    low_support = per_au[per_au["low_support"]].copy()

    with pd.ExcelWriter(path) as writer:
        readme.to_excel(writer, "README", index=False)
        aligned.to_excel(writer, "aligned_frames", index=False)
        option_a_df.to_excel(writer, "option_a", index=False)
        per_au.to_excel(writer, "option_b_per_au", index=False)

        if not low_support.empty:
            low_support.to_excel(writer, "low_support_aus", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compact IG-AU intensity plausibility evaluation.")
    parser.add_argument("--ig_curve", required=True, help="Path to <video_id>_ig_temporal.xlsx.")
    parser.add_argument("--au_csv", required=True, help="Path to AU timeline CSV for the same video.")
    parser.add_argument("--label", required=True, help="pain, ekel, disgust, 0, or 1.")
    parser.add_argument(
        "--au_mode",
        default="target",
        choices=[
            "label",
            "target",
            "target_label",
            "pred",
            "predicted",
            "predicted_label",
            "pain",
            "disgust",
            "ekel",
            "pain_specific",
            "disgust_specific",
            "shared",
            "all_relevant",
        ],
    )
    parser.add_argument("--video_id", default=None)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--t_start", type=float, default=1.5)
    parser.add_argument("--t_end", type=float, default=8.5)
    parser.add_argument("--au_step", type=float, default=AU_STEP)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--au43_min_duration_s", type=float, default=0.5)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--no_plots", action="store_true")
    return parser.parse_args()


def read_ig_curve(path: str) -> pd.DataFrame:
    """
    Read the current IG temporal Excel format.

    Expected sheet: per_frame
    Required columns:
    - selected_frame_position_1based
    - ig_score
    - frame_path
    """
    path = str(path)

    if not path.endswith(".xlsx"):
        raise ValueError(f"Unsupported IG curve file format: {path}. Expected .xlsx")

    df = pd.read_excel(path, sheet_name="per_frame")
    df.columns = [str(c).strip() for c in df.columns]

    required = {"selected_frame_position_1based", "ig_score", "frame_path"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"IG Excel missing required columns: {sorted(missing)}. "
            f"Found columns: {list(df.columns)}."
        )

    df = df.rename(columns={"selected_frame_position_1based": "frame_position"})
    df["frame_position"] = pd.to_numeric(df["frame_position"], errors="coerce").astype("Int64")
    df["ig_score"] = pd.to_numeric(df["ig_score"], errors="coerce")

    return df.dropna(subset=["frame_position", "ig_score"]).reset_index(drop=True)


def main() -> None:
    args = parse_args()

    au_temporal_dir = resolve_au_temporal_out_dir(args.out_dir)
    os.makedirs(au_temporal_dir, exist_ok=True)

    label = normalize_label(args.label)
    video_id = args.video_id or infer_video_id(args.ig_curve)

    ig_meta = read_ig_temporal_metadata(args.ig_curve)

    predicted_label = normalize_label_value(ig_meta.get("predicted_label"))
    target_label = normalize_label_value(ig_meta.get("target_label"))
    correct = prediction_correct(label, predicted_label)

    au_mode_resolved = resolve_au_mode(
        args.au_mode,
        actual_label=label,
        predicted_label=predicted_label,
        target_label=target_label,
    )
    selected_aus = AU_GROUPS[au_mode_resolved]

    ig_df = read_ig_curve(args.ig_curve)
    au_df = load_au_csv(args.au_csv)

    aligned = align_ig_to_au(
        ig_df,
        au_df,
        args.fps,
        args.t_start,
        args.t_end,
        args.au_step,
    )

    aligned_with_a, option_a_summary = option_a(
        aligned,
        selected_aus,
        args.t_start,
        args.t_end,
        args.topk,
    )

    per_au, option_b_summary = option_b(aligned_with_a, selected_aus)
    au43_summary = au43_duration_check(au_df, args.au43_min_duration_s, args.au_step)

    option_a_df = pd.DataFrame([{
        "video_id": video_id,
        "actual_label": label,
        "predicted_label": predicted_label,
        "target_label": target_label,
        "prediction_correct": correct,
        "target_is_actual": target_label == label if target_label and label else None,
        "target_is_predicted": target_label == predicted_label if target_label and predicted_label else None,
        "prob_pain": ig_meta.get("prob_pain"),
        "prob_ekel": ig_meta.get("prob_ekel"),
        "logit": ig_meta.get("logit"),
        "label": label,
        "au_mode": au_mode_resolved,
        **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in option_a_summary.items()},
    }])

    plot_paths = {}
    if not args.no_plots:
        plot_paths = save_plots(aligned_with_a, per_au, au_temporal_dir, video_id, label)

    readme = pd.DataFrame([
        ["Purpose", "Per-video IG-AU temporal plausibility evaluation."],
        ["Option A1", "Spearman correlation between normalized positive IG support and selected AU intensity sum."],
        ["Option A2", f"Top-{args.topk} overlap between highest IG frames and highest AU-sum/AU-max frames."],
        ["Option B", "Spearman correlation between normalized positive IG support and each active, theory-selected AU."],
        ["Low support AUs", f"Active AUs with active_ratio < {LOW_SUPPORT_THRESHOLD}; interpret correlations cautiously."],
        ["AU43 check", f"Eye closure duration check on full AU timeline, threshold {args.au43_min_duration_s}s."],
    ], columns=["Item", "Description"])

    excel_path = os.path.join(au_temporal_dir, f"{video_id}_ig_au_results.xlsx")
    write_excel(excel_path, readme, aligned_with_a, option_a_df, per_au)

    summary_json = os.path.join(au_temporal_dir, f"{video_id}_ig_au_summary.json")

    summary = {
        "metadata": {
            "video_id": video_id,
            "label_input": args.label,
            "label_normalized": label,
            "actual_label": label,
            "predicted_label": predicted_label,
            "predicted_class": ig_meta.get("predicted_class"),
            "target_label": target_label,
            "target_class": ig_meta.get("target_class"),
            "prediction_correct": correct,
            "target_is_actual": target_label == label if target_label and label else None,
            "target_is_predicted": target_label == predicted_label if target_label and predicted_label else None,
            "prob_pain": ig_meta.get("prob_pain"),
            "prob_ekel": ig_meta.get("prob_ekel"),
            "logit": ig_meta.get("logit"),
            "au_mode_input": args.au_mode,
            "au_mode_resolved": au_mode_resolved,
            "selected_aus": selected_aus,
            "fps": args.fps,
            "t_start": args.t_start,
            "t_end": args.t_end,
            "topk": args.topk,
            "ig_curve": os.path.abspath(args.ig_curve),
            "au_csv": os.path.abspath(args.au_csv),
            "au_output_type": "au_temporal",
            "au_output_dir": os.path.abspath(au_temporal_dir),
        },
        "option_a": option_a_summary,
        "option_b": option_b_summary,
        "au43_eye_closure_duration_check": au43_summary,
        "outputs": {
            "excel": os.path.abspath(excel_path),
            "summary_json": os.path.abspath(summary_json),
            **plot_paths,
        },
    }

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[OK] IG-AU evaluation complete: {video_id}")
    print(f"     label={label} | au_mode={au_mode_resolved}")
    print(f"     excel={excel_path}")
    print(f"     summary={summary_json}")


if __name__ == "__main__":
    main()