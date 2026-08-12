#!/usr/bin/env python3
"""
Descriptive temporal summaries of IG and Grad-CAM explanations for one video.

These summaries characterize when explanation relevance occurs across the
video sequence. They are exploratory and separate from the faithfulness and
AU-based plausibility evaluations.

For Grad-CAM, the temporal summary aggregates spatial activation within each
frame; Grad-CAM itself is not treated as a temporal attribution method.

This runner creates lightweight temporal outputs without overlay frames or MP4.

Outputs:
- <video_id>_ig_temporal.xlsx
- <video_id>_ig_temporal.png
- <video_id>_ig_temporal_summary.json

- <video_id>_gradcam_temporal.xlsx
- <video_id>_gradcam_temporal.png
- <video_id>_gradcam_temporal_summary.json
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import torch

from src.XAI.evaluation.xai_common import (
    LABEL_MAP,
    append_xai_index,
    base_metadata,
    frame_time_from_path,
    prepare_xai_sample,
    save_json,
)
from src.XAI.grad_CAM.grad_CAM import VAEGradCAM
from src.XAI.integrated_gradients.integrated_gradients import (
    IntegratedGradients,
    frame_importance_from_attributions,
)




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create temporal XAI summaries for IG and Grad-CAM."
    )
    parser.add_argument("--config", required=True, help="Path to transformer output config YAML.")
    parser.add_argument("--video_id", required=True, help="Video id.")
    parser.add_argument("--split", default=None, help="Override split from config.xai.split.")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cuda or cpu.")

    parser.add_argument(
        "--target_class",
        default="pred",
        choices=["pred", "pain", "ekel", "0", "1"],
        help="Class explained by XAI. Default: predicted class.",
    )

    parser.add_argument("--ig_steps", type=int, default=None)
    parser.add_argument("--topk", type=int, default=5)

    parser.add_argument(
        "--gradcam_threshold",
        type=float,
        default=0.03,
        help="Threshold for Grad-CAM active fraction. Does not affect cam_mean, cam_sum, or cam_max.",
    )

    return parser.parse_args()


def resolve_target_class(target_arg: str, predicted_class: int) -> int:
    if target_arg == "pred":
        return int(predicted_class)
    if target_arg in {"0", "pain"}:
        return 0
    if target_arg in {"1", "ekel"}:
        return 1
    raise ValueError(f"Unsupported target_class: {target_arg}")


def tick_positions(n_frames: int, n_ticks: int = 11) -> list[int]:
    if n_frames <= n_ticks:
        return list(range(1, n_frames + 1))

    ticks = np.linspace(1, n_frames, n_ticks)
    ticks = [int(round(v)) for v in ticks]
    return sorted(set(ticks))


def add_frame_metadata(df: pd.DataFrame, selected_paths: list[str], fps: int) -> pd.DataFrame:
    original_frame_numbers = []
    time_secs = []
    frame_paths = []

    for i in range(len(df)):
        frame_path = selected_paths[i] if i < len(selected_paths) else ""
        original_frame_number, time_sec = frame_time_from_path(frame_path, fps=fps)

        frame_paths.append(frame_path)
        original_frame_numbers.append(original_frame_number)
        time_secs.append(time_sec)

    df.insert(0, "selected_frame_index_0based", list(range(len(df))))
    df.insert(1, "selected_frame_position_1based", list(range(1, len(df) + 1)))
    df.insert(2, "original_frame_number", original_frame_numbers)
    df.insert(3, "time_sec", time_secs)
    df.insert(4, "frame_path", frame_paths)

    return df


def save_temporal_plot(
    df: pd.DataFrame,
    score_column: str,
    out_path: str,
    title: str,
    ylabel: str,
    topk: int,
) -> None:
    n_frames = len(df)
    x = df["selected_frame_position_1based"].astype(int).tolist()
    y = df[score_column].astype(float).tolist()

    top_positions = set(
        df.sort_values(score_column, ascending=False)
        .head(topk)["selected_frame_position_1based"]
        .astype(int)
        .tolist()
    )

    ticks = tick_positions(n_frames=n_frames, n_ticks=11)

    plt.figure(figsize=(16, 4.8))
    ax = plt.gca()

    bars = ax.bar(x, y, width=0.8, align="center")

    for pos, bar in zip(x, bars):
        if pos in top_positions:
            bar.set_hatch("//")
            bar.set_linewidth(1.5)

    ax.set_xlim(0.5, n_frames + 0.5)
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(pos) for pos in ticks])
    ax.set_xlabel("Selected frame position")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    time_labels = []
    for pos in ticks:
        row = df[df["selected_frame_position_1based"] == pos]
        if len(row) == 0:
            time_labels.append("NA")
            continue

        t = row.iloc[0].get("time_sec")
        if pd.isna(t):
            time_labels.append("NA")
        else:
            time_labels.append(f"{float(t):.2f}s")

    ax_top = ax.secondary_xaxis("top")
    ax_top.set_xticks(ticks)
    ax_top.set_xticklabels(time_labels)
    ax_top.set_xlabel("Time in original video")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_temporal_excel(
    df: pd.DataFrame,
    out_path: str,
    metadata: dict[str, Any],
    score_column: str,
    topk: int,
    readme_rows: list[dict[str, str]],
) -> None:
    top_df = df.sort_values(score_column, ascending=False).head(topk).copy()
    meta_df = pd.DataFrame([metadata])
    readme_df = pd.DataFrame(readme_rows)

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        readme_df.to_excel(writer, sheet_name="README", index=False)
        meta_df.to_excel(writer, sheet_name="metadata", index=False)
        df.to_excel(writer, sheet_name="per_frame", index=False)
        top_df.to_excel(writer, sheet_name=f"top{topk}", index=False)


def minmax_norm(values: pd.Series) -> pd.Series:
    min_v = float(values.min())
    max_v = float(values.max())
    if max_v <= min_v:
        return pd.Series([0.0] * len(values), index=values.index)
    return (values - min_v) / (max_v - min_v)


def compute_ig_summary(sample, target_class: int, ig_steps: int, topk: int, config_path: str) -> None:
    ig_extractor = IntegratedGradients(sample.model.transformer_model)

    attributions, delta = ig_extractor.attribute(
        inputs=sample.seq_input,
        baselines=torch.zeros_like(sample.seq_input),
        target=target_class,
        mask=sample.mask,
        n_steps=ig_steps,
    )

    frame_scores = frame_importance_from_attributions(
        attributions,
        mask=sample.mask,
    )[0]

    if int(topk) < 1:
        raise ValueError(
            f"topk must be at least 1, got {topk}"
        )

    valid_mask = (
        sample.mask[0].bool()
        if sample.mask is not None
        else torch.ones_like(
            frame_scores,
            dtype=torch.bool,
        )
    )

    n_valid = int(valid_mask.sum().item())
    required_positive = min(
        int(topk),
        n_valid,
    )
    n_positive = int(
        (
            (frame_scores > 0.0)
            & valid_mask
        ).sum().item()
    )

    if n_positive < required_positive:
        raise RuntimeError(
            "Positive IG support is insufficient for temporal top-k. "
            f"Available positive frames={n_positive}, "
            f"required={required_positive}."
        )

    scores = frame_scores.detach().cpu().flatten().tolist()

    df = pd.DataFrame({"ig_score": [float(v) for v in scores]})
    df = add_frame_metadata(
        df=df,
        selected_paths=sample.selected_paths,
        fps=int(sample.cfg["data"]["fps"]),
    )
    df["ig_rank"] = df["ig_score"].rank(method="first", ascending=False).astype(int)
    df["ig_score_norm_0_1"] = minmax_norm(df["ig_score"])

    metadata = base_metadata(sample, config_path)
    metadata.update(
        {
            "xai_mode": "ig_temporal_summary",
            "target_class": int(target_class),
            "target_label": LABEL_MAP.get(int(target_class), str(target_class)),
            "ig_steps": int(ig_steps),
            "topk": int(topk),
            "ig_completeness_delta": delta.detach().cpu().tolist(),
        }
    )

    out_prefix = os.path.join(sample.base_dir, sample.video_id)
    out_xlsx = f"{out_prefix}_ig_temporal.xlsx"
    out_png = f"{out_prefix}_ig_temporal.png"
    out_json = f"{out_prefix}_ig_temporal_summary.json"

    save_temporal_excel(
        df=df,
        out_path=out_xlsx,
        metadata=metadata,
        score_column="ig_score",
        topk=topk,
        readme_rows=[
            {
                "field": "ig_score",
                "meaning": "Normalized positive Integrated Gradients support score per selected frame. Signed feature attributions are summed first; negative net frame contributions are then set to zero.",
            },
            {
                "field": "ig_score_norm_0_1",
                "meaning": "Min-max display normalization of the non-negative IG support score within this video.",
            },
            {
                "field": "time_sec",
                "meaning": "Timestamp in the original video, computed from original frame number / fps.",
            },
        ],
    )

    save_temporal_plot(
        df=df,
        score_column="ig_score",
        out_path=out_png,
        title="Positive Integrated Gradients temporal support",
        ylabel="Normalized positive IG support",
        topk=topk,
    )

    summary = {
        "metadata": metadata,
        "summary": {
            "n_frames": int(len(df)),
            "ig_score_min": float(df["ig_score"].min()),
            "ig_score_max": float(df["ig_score"].max()),
            "ig_score_mean": float(df["ig_score"].mean()),
            "top_frames": df.sort_values("ig_score", ascending=False)
            .head(topk)
            .to_dict(orient="records"),
        },
        "outputs": {
            "excel": out_xlsx,
            "png": out_png,
            "json": out_json,
        },
    }

    save_json(summary, out_json)

    index_path = os.path.join(os.path.dirname(os.path.dirname(sample.base_dir)), "xai_index.csv")
    append_xai_index(
        {
            "video_id": sample.video_id,
            "split": sample.split,
            "model_name": sample.model_name,
            "mode": "ig_temporal_summary",
            "predicted_label": sample.pred_label,
            "target_class": int(target_class),
            "target_label": LABEL_MAP.get(int(target_class), str(target_class)),
            "ig_steps": int(ig_steps),
            "topk": int(topk),
            "results_path": out_json,
            "excel_path": out_xlsx,
            "plot_path": out_png,
        },
        index_path,
    )

    print(f"[INFO] IG temporal Excel saved to: {out_xlsx}")
    print(f"[INFO] IG temporal plot saved to:  {out_png}")
    print(f"[INFO] IG temporal JSON saved to:  {out_json}")


def compute_gradcam_temporal_summary(
    sample,
    target_class: int,
    threshold: float,
    topk: int,
    config_path: str,
) -> None:
    gradcam_extractor = VAEGradCAM(sample.model)

    result = gradcam_extractor(
        video=sample.video_input,
        target_class=int(target_class),
        mask=sample.mask,
    )

    cam = result["cam"][0].detach().cpu()  # [N, Hc, Wc]

    cam_sum = cam.sum(dim=(1, 2)).numpy()
    cam_mean = cam.mean(dim=(1, 2)).numpy()
    cam_max = cam.amax(dim=(1, 2)).numpy()
    cam_active_fraction = (cam >= float(threshold)).float().mean(dim=(1, 2)).numpy()

    df = pd.DataFrame(
        {
            "cam_sum": [float(v) for v in cam_sum],
            "cam_mean": [float(v) for v in cam_mean],
            "cam_max": [float(v) for v in cam_max],
            "cam_active_fraction": [float(v) for v in cam_active_fraction],
            "cam_threshold": float(threshold),
        }
    )

    df = add_frame_metadata(
        df=df,
        selected_paths=sample.selected_paths,
        fps=int(sample.cfg["data"]["fps"]),
    )

    df["cam_mean_rank"] = df["cam_mean"].rank(method="first", ascending=False).astype(int)
    df["cam_sum_rank"] = df["cam_sum"].rank(method="first", ascending=False).astype(int)
    df["cam_mean_norm_0_1"] = minmax_norm(df["cam_mean"])
    df["cam_sum_norm_0_1"] = minmax_norm(df["cam_sum"])

    metadata = base_metadata(sample, config_path)
    metadata.update(
        {
            "xai_mode": "gradcam_temporal_summary",
            "target_class": int(target_class),
            "target_label": LABEL_MAP.get(int(target_class), str(target_class)),
            "topk": int(topk),
            "cam_threshold": float(threshold),
            "gradcam_score_column_for_plot": "cam_mean",
            "note": (
                "This is a temporal summary of spatial Grad-CAM evidence. "
                "It is not a temporal attribution method like Integrated Gradients. "
                "The threshold only affects cam_active_fraction."
            ),
        }
    )

    out_prefix = os.path.join(sample.base_dir, sample.video_id)
    out_xlsx = f"{out_prefix}_gradcam_temporal.xlsx"
    out_png = f"{out_prefix}_gradcam_temporal.png"
    out_json = f"{out_prefix}_gradcam_temporal_summary.json"

    save_temporal_excel(
        df=df,
        out_path=out_xlsx,
        metadata=metadata,
        score_column="cam_mean",
        topk=topk,
        readme_rows=[
            {
                "field": "cam_mean",
                "meaning": "Mean Grad-CAM activation per selected frame.",
            },
            {
                "field": "cam_sum",
                "meaning": "Sum of Grad-CAM activation per selected frame.",
            },
            {
                "field": "cam_max",
                "meaning": "Maximum Grad-CAM activation per selected frame.",
            },
            {
                "field": "cam_active_fraction",
                "meaning": "Fraction of Grad-CAM pixels above cam_threshold.",
            },
            {
                "field": "cam_threshold",
                "meaning": "Threshold used only for cam_active_fraction.",
            },
        ],
    )

    save_temporal_plot(
        df=df,
        score_column="cam_mean",
        out_path=out_png,
        title="Temporal summary of spatial Grad-CAM evidence",
        ylabel="Mean Grad-CAM activation",
        topk=topk,
    )

    summary = {
        "metadata": metadata,
        "summary": {
            "n_frames": int(len(df)),
            "cam_mean_min": float(df["cam_mean"].min()),
            "cam_mean_max": float(df["cam_mean"].max()),
            "cam_mean_mean": float(df["cam_mean"].mean()),
            "cam_threshold": float(threshold),
            "top_frames": df.sort_values("cam_mean", ascending=False)
            .head(topk)
            .to_dict(orient="records"),
        },
        "outputs": {
            "excel": out_xlsx,
            "png": out_png,
            "json": out_json,
        },
    }

    save_json(summary, out_json)

    index_path = os.path.join(os.path.dirname(os.path.dirname(sample.base_dir)), "xai_index.csv")
    append_xai_index(
        {
            "video_id": sample.video_id,
            "split": sample.split,
            "model_name": sample.model_name,
            "mode": "gradcam_temporal_summary",
            "predicted_label": sample.pred_label,
            "target_class": int(target_class),
            "target_label": LABEL_MAP.get(int(target_class), str(target_class)),
            "cam_threshold": float(threshold),
            "topk": int(topk),
            "results_path": out_json,
            "excel_path": out_xlsx,
            "plot_path": out_png,
        },
        index_path,
    )

    print(f"[INFO] Grad-CAM temporal Excel saved to: {out_xlsx}")
    print(f"[INFO] Grad-CAM temporal plot saved to:  {out_png}")
    print(f"[INFO] Grad-CAM temporal JSON saved to:  {out_json}")


def main() -> None:
    args = parse_args()

    sample = prepare_xai_sample(
        args.config,
        args.video_id,
        split=args.split,
        device_override=args.device,
    )

    target_class = resolve_target_class(args.target_class, predicted_class=sample.pred_idx)
    ig_steps = args.ig_steps or int(sample.cfg["xai"].get("ig_steps", 50))
    topk = int(args.topk)

    compute_ig_summary(
        sample=sample,
        target_class=target_class,
        ig_steps=ig_steps,
        topk=topk,
        config_path=args.config,
    )

    compute_gradcam_temporal_summary(
        sample=sample,
        target_class=target_class,
        threshold=float(args.gradcam_threshold),
        topk=topk,
        config_path=args.config,
    )

    print(f"[OK] temporal XAI summaries saved to: {sample.base_dir}")


if __name__ == "__main__":
    main()
