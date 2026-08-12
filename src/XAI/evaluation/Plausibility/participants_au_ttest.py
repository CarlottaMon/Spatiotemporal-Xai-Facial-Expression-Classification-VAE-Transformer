#!/usr/bin/env python3
"""
Paired participant-level comparison of AU activity between pain and disgust.

For each AU, the active-frame fraction is computed per participant,
separately for pain and disgust. Pain and disgust are compared with a
two-sided paired-samples t-test (participants as the paired unit),
Holm-corrected across AUs. A Wilcoxon signed-rank test is added as a
robustness check.

Variance across participant-level differences is checked BEFORE running the
t-test: AUs with no variance (e.g. constant zero, or any other constant
difference) are marked as not testable, with an explicit reason, instead of
producing a NaN t-value silently.

Alongside the participant-level means (equal weight per participant, used
for the test itself), pooled frame-level percentages are reported for
comparison (equal weight per frame; differs when videos have unequal frame
counts). mean_diff and the CI are reported in percentage points.

--au-scope controls which AUs are analyzed:
  relevant (default) -> the 11 theoretically relevant AUs
  all                 -> every AU column found in the timeline files

Reuses label mapping, timeline loading and AU column detection from
evaluation_AU_annotation_excels.py to avoid duplicating that logic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.XAI.evaluation.Plausibility.evaluation_AU_annotation_excels import (
    RELEVANT_AUS,
    au_sort_key,
    build_label_map,
    get_au_columns,
    load_and_clean_data,
)


def check_frame_counts(df: pd.DataFrame) -> None:
    """Warn if videos contribute unequal numbers of frames in the time window."""
    counts = df.groupby("video_id").size()
    if counts.nunique() > 1:
        print(
            f"Warning: frame counts per video vary ({counts.min()}-{counts.max()}). "
            "Participant-level means implicitly weight videos by frame count.",
            flush=True,
        )


def compute_participant_au_fractions(df: pd.DataFrame, au_columns: list[str]) -> pd.DataFrame:
    """Active-frame fraction per participant, label and AU."""
    melted = df.melt(
        id_vars=["participant", "label"],
        value_vars=au_columns,
        var_name="au",
        value_name="intensity",
    )
    melted["active"] = melted["intensity"].gt(0)
    return (
        melted.groupby(["participant", "label", "au"], as_index=False)["active"]
        .mean()
        .rename(columns={"active": "active_frame_fraction"})
    )


def compute_pooled_frame_percent(df: pd.DataFrame, au_columns: list[str]) -> pd.DataFrame:
    """Pooled (frame-weighted) active-frame percentage per AU and class, wide by label."""
    melted = df.melt(id_vars=["label"], value_vars=au_columns, var_name="au", value_name="intensity")
    melted["active"] = melted["intensity"].gt(0)
    pooled = melted.groupby(["au", "label"], as_index=False)["active"].mean()
    pooled["pooled_active_frame_percent"] = pooled["active"] * 100
    wide = pooled.pivot(index="au", columns="label", values="pooled_active_frame_percent").reset_index()
    return wide.rename(columns={
        "pain": "pooled_active_frame_percent_pain",
        "disgust": "pooled_active_frame_percent_disgust",
    })


def build_paired_table(fractions: pd.DataFrame) -> pd.DataFrame:
    """One row per participant x AU, with pain/disgust side by side."""
    wide = fractions.pivot(
        index=["participant", "au"], columns="label", values="active_frame_fraction"
    ).reset_index()
    return wide.dropna(subset=["pain", "disgust"])


def holm_correction(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down correction for multiple testing, preserving NaNs."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)

    valid = np.isfinite(p_values)
    valid_p = p_values[valid]
    if len(valid_p) == 0:
        return adjusted

    order = np.argsort(valid_p)
    n = len(valid_p)
    adjusted_sorted = np.minimum(
        np.maximum.accumulate((n - np.arange(n)) * valid_p[order]), 1.0
    )
    adjusted_valid = np.empty(n)
    adjusted_valid[order] = adjusted_sorted
    adjusted[valid] = adjusted_valid
    return adjusted


def paired_ttest_per_au(wide: pd.DataFrame) -> pd.DataFrame:
    """
    Paired pain-vs-disgust test per AU, Holm-corrected across the tested AUs.

    mean_diff_pp / ci95_*_pp: pain minus disgust, in percentage points.
    positive -> higher activity in pain, negative -> higher activity in disgust.

    Variance of the participant-level differences is checked before the
    t-test. AUs without variance are marked testable=False with a reason,
    instead of silently producing a NaN t-value.
    """
    rows = []
    for au in sorted(wide["au"].unique(), key=au_sort_key):
        sub = wide[wide["au"] == au].sort_values("participant")
        pain, disgust = sub["pain"].to_numpy(dtype=float), sub["disgust"].to_numpy(dtype=float)
        diff = pain - disgust
        n = len(diff)
        n_nonzero = int(np.count_nonzero(~np.isclose(diff, 0.0)))
        diff_sd = diff.std(ddof=1) if n > 1 else 0.0
        testable = n > 1 and not np.isclose(diff_sd, 0.0)

        if testable:
            t_stat, p_raw = stats.ttest_rel(pain, disgust)
            dz = diff.mean() / diff_sd
            se = diff_sd / np.sqrt(n)
            ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=diff.mean(), scale=se)
            reason = ""
        else:
            t_stat, p_raw, dz = np.nan, np.nan, np.nan
            ci_low = ci_high = diff.mean()
            reason = "n<=1 participant pair" if n <= 1 else "no variance in participant differences (pain-disgust constant)"

        if n_nonzero > 0:
            w_stat, w_p_raw = stats.wilcoxon(diff, zero_method="pratt", method="auto")
        else:
            w_stat, w_p_raw = np.nan, np.nan

        rows.append({
            "au": au,
            "n_participants": n,
            "n_nonzero_pairs": n_nonzero,
            "testable": testable,
            "reason": reason,
            "mean_pain_percent": pain.mean() * 100,
            "mean_disgust_percent": disgust.mean() * 100,
            "mean_diff_pp": diff.mean() * 100,
            "t": t_stat,
            "df": n - 1,
            "p_raw": p_raw,
            "cohens_dz": dz,
            "ci95_low_pp": ci_low * 100,
            "ci95_high_pp": ci_high * 100,
            "wilcoxon_stat": w_stat,
            "wilcoxon_p_raw": w_p_raw,
        })

    results = pd.DataFrame(rows)
    results["p_holm"] = holm_correction(results["p_raw"].to_numpy())
    results["wilcoxon_p_holm"] = holm_correction(results["wilcoxon_p_raw"].to_numpy())
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Paired pain-vs-disgust AU t-tests.")
    parser.add_argument("--au-root", type=Path, required=True)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--au-scope", choices=["relevant", "all"], default="relevant",
                         help="'relevant' = 11 theoretically relevant AUs, 'all' = every annotated AU")
    parser.add_argument("--out-dir", type=Path, default=Path("./output"))
    parser.add_argument("--t-start", type=float, default=1.5)
    parser.add_argument("--t-end", type=float, default=8.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    label_map = build_label_map(args.frames_root)
    raw_df = load_and_clean_data(args.au_root, label_map, args.t_start, args.t_end)
    check_frame_counts(raw_df)
    au_columns = RELEVANT_AUS if args.au_scope == "relevant" else get_au_columns(raw_df.columns)

    fractions = compute_participant_au_fractions(raw_df, au_columns)
    wide = build_paired_table(fractions)
    results = paired_ttest_per_au(wide)

    pooled = compute_pooled_frame_percent(raw_df, au_columns)
    results = results.merge(pooled, on="au", how="left")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"au_pain_disgust_ttests_{args.au_scope}.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        wide.to_excel(writer, sheet_name="Participant_AU_Fractions", index=False)
        results.to_excel(writer, sheet_name="Paired_Tests", index=False)

    print(f"Done. {len(wide)} participant-AU pairs across {wide['au'].nunique()} AUs.")
    print(f"Results: {out_path}")


if __name__ == "__main__":
    main()
