#!/usr/bin/env python3
"""
Grad-CAM spatial plausibility evaluation using fixed facial ROIs.

For every evaluated frame, the script computes:
1. the fraction A(R) of total Grad-CAM relevance inside each ROI,
2. the relative ROI area,
3. the area-normalized relevance density A_norm(R),
4. pain-specific, disgust-specific, and shared ROI scores,
5. the class-specific expected-minus-alternative contrast.

The model explanation target is the predicted class by default.

The sequence mask excludes padded positions so that ROI metrics are computed
only for real frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from src.XAI.evaluation.xai_common import (
    LABEL_MAP,
    append_xai_index,
    base_metadata,
    prepare_xai_sample,
    resolve_target_class,
)
from src.XAI.grad_CAM.grad_CAM import VAEGradCAM


EPS = 1e-8

# Normalized (x1, y1, x2, y2) coordinates on the aligned face crop
ROI_BOXES = {
    "brow_upper_face": {
        "box": (0.18, 0.12, 0.82, 0.38),
        "aus": ["AU4"],
        "description": "brow / upper-face region",
    },
    "eyes": {
        "box": (0.12, 0.27, 0.88, 0.50),
        "aus": ["AU6", "AU7", "AU43"],
        "description": "eye and eyelid region",
    },
    "nose_upper_lip": {
        "box": (0.28, 0.48, 0.72, 0.78),
        "aus": ["AU9", "AU10"],
        "description": "nose and upper-lip region",
    },
    "lower_mouth_chin": {
        "box": (0.22, 0.78, 0.78, 0.995),
        "aus": ["AU15", "AU16", "AU17", "AU25", "AU26"],
        "description": "lower mouth, lower lip and chin region",
    },
}
# Only class-specific ROIs
# The AU9/AU10 region is shared by pain and disgust and is reported separately
SPECIFIC_ROI_GROUPS = {
    "pain": ("brow_upper_face", "eyes"),
    "disgust": ("lower_mouth_chin",),
}

SHARED_ROIS = ("nose_upper_lip",)


@dataclass(frozen=True)
class CAMUnit:
    frame_path: str
    cam: torch.Tensor


@dataclass(frozen=True)
class FrameROIResult:
    frame_index_0based: int
    frame_position_1based: int
    frame_path: str
    frame_cam_sum: float

    pain_specific_area_norm_score: float
    disgust_specific_area_norm_score: float
    shared_area_norm_score: float

    expected_specific_area_norm_score: float
    alternative_specific_area_norm_score: float
    expected_minus_alternative_area_norm: float

    roi_raw_sums: dict[str, float]
    roi_fractions: dict[str, float]
    roi_area_fractions: dict[str, float]
    roi_area_norm: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grad-CAM ROI spatial plausibility evaluation."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--video_id", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--target_class",
        default="pred",
        choices=["pred", "pain", "disgust", "ekel", "0", "1"],
        help="Class explained by Grad-CAM. Default: predicted class.",
    )
    parser.add_argument(
        "--out_prefix",
        default=None,
        help="Optional output prefix. Default: video_id.",
    )
    return parser.parse_args()


def normalize_label(value: str) -> str:
    text = str(value).strip().lower()
    if text in {"0", "pain", "schmerz"}:
        return "pain"
    if text in {"1", "disgust", "ekel"}:
        return "disgust"
    raise ValueError(f"Unsupported label: {value!r}")


def infer_actual_label(video_id: str) -> str | None:
    text = video_id.lower()
    parts = text.split("_")

    if "no_pain" in text or ("no" in parts and "pain" in parts):
        return None
    if "ekel" in parts or "disgust" in parts:
        return "disgust"
    if "pain" in parts or "druck" in parts:
        return "pain"
    return None


def box_to_slices(
    box: tuple[float, float, float, float],
    height: int,
    width: int,
) -> tuple[slice, slice]:
    x1, y1, x2, y2 = box

    if not (
        0.0 <= x1 < x2 <= 1.0
        and 0.0 <= y1 < y2 <= 1.0
    ):
        raise ValueError(f"Invalid normalized ROI box: {box}")

    col1 = max(0, min(width - 1, int(round(x1 * width))))
    col2 = max(col1 + 1, min(width, int(round(x2 * width))))
    row1 = max(0, min(height - 1, int(round(y1 * height))))
    row2 = max(row1 + 1, min(height, int(round(y2 * height))))

    return slice(row1, row2), slice(col1, col2)


# Return sequence positions marked as valid by the model mask.
# Padding positions are excluded.
def valid_frame_indices(
    mask: torch.Tensor | None,
    sequence_length: int,
) -> list[int]:
    if mask is None:
        return list(range(sequence_length))

    if mask.shape != (1, sequence_length):
        raise ValueError(
            f"Expected mask [1, {sequence_length}], "
            f"got {tuple(mask.shape)}"
        )

    return (
        torch.where(mask[0].bool())[0]
        .detach()
        .cpu()
        .tolist()
    )


# Build one evaluation unit for each valid, non-padding frame.
def build_cam_units(
    cam: torch.Tensor,
    selected_paths: list[str],
    valid_indices: list[int],
) -> list[CAMUnit]:
    return [
        CAMUnit(
            frame_path=(
                selected_paths[index]
                if index < len(selected_paths)
                else ""
            ),
            cam=cam[index],
        )
        for index in valid_indices
    ]


def compute_roi_values(
    cam_frame: torch.Tensor,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
]:
    """
    Compute A(R), area(R), and A_norm(R) for one Grad-CAM map

    area(R) is calculated from the heatmap pixels selected by
    box_to_slices, matching |R| / |Omega|

    A_norm(R) = A(R) / area(R), so values above 1 indicate higher
    relevance density than expected from the ROI area alone.
    ROIs may overlap, so the same Grad-CAM pixels can contribute to
    more than one ROI. ROI relevance fractions therefore do not need
    to sum to 1.
    """
    if cam_frame.ndim != 2:
        raise ValueError(
            f"Expected CAM frame [H, W], got {tuple(cam_frame.shape)}"
        )

    cam = cam_frame.detach().float().cpu().clamp(min=0)

    height, width = cam.shape
    frame_sum = float(cam.sum().item())
    frame_pixels = height * width

    raw_sums: dict[str, float] = {}
    fractions: dict[str, float] = {}
    area_fractions: dict[str, float] = {}
    area_norm: dict[str, float] = {}

    for roi_name, spec in ROI_BOXES.items():
        rows, cols = box_to_slices(
            spec["box"],
            height=height,
            width=width,
        )

        roi_sum = float(cam[rows, cols].sum().item())
        roi_pixels = (
            (rows.stop - rows.start)
            * (cols.stop - cols.start)
        )
        area_fraction = roi_pixels / frame_pixels

        fraction = (
            roi_sum / (frame_sum + EPS)
            if frame_sum > 0
            else 0.0
        )

        raw_sums[roi_name] = roi_sum
        fractions[roi_name] = fraction
        area_fractions[roi_name] = area_fraction
        area_norm[roi_name] = fraction / area_fraction

    return raw_sums, fractions, area_fractions, area_norm


def mean_group_score(
    roi_values: dict[str, float],
    roi_names: tuple[str, ...],
) -> float:
    values = [roi_values[name] for name in roi_names]
    return float(sum(values) / len(values))


def evaluate_cam_units(
    units: list[CAMUnit],
    explained_label: str,
) -> list[FrameROIResult]:
    explained_label = normalize_label(explained_label)
    rows: list[FrameROIResult] = []

    for frame_index, unit in enumerate(units):
        (
            raw_sums,
            fractions,
            area_fractions,
            area_norm,
        ) = compute_roi_values(unit.cam)

        pain_score = mean_group_score(
            area_norm,
            SPECIFIC_ROI_GROUPS["pain"],
        )
        disgust_score = mean_group_score(
            area_norm,
            SPECIFIC_ROI_GROUPS["disgust"],
        )
        shared_score = mean_group_score(
            area_norm,
            SHARED_ROIS,
        )
        # Compare the class-specific ROI scores; the shared ROI is kept separate
        if explained_label == "pain":
            expected = pain_score
            alternative = disgust_score
        else:
            expected = disgust_score
            alternative = pain_score

        rows.append(
            FrameROIResult(
                frame_index_0based=frame_index,
                frame_position_1based=frame_index + 1,
                frame_path=unit.frame_path,
                frame_cam_sum=float(
                    unit.cam.detach()
                    .float()
                    .cpu()
                    .clamp(min=0)
                    .sum()
                    .item()
                ),
                pain_specific_area_norm_score=pain_score,
                disgust_specific_area_norm_score=disgust_score,
                shared_area_norm_score=shared_score,
                expected_specific_area_norm_score=expected,
                alternative_specific_area_norm_score=alternative,
                expected_minus_alternative_area_norm=(
                    expected - alternative
                ),
                roi_raw_sums=raw_sums,
                roi_fractions=fractions,
                roi_area_fractions=area_fractions,
                roi_area_norm=area_norm,
            )
        )

    return rows


def mean_std(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "std": None}

    array = np.asarray(values, dtype=float)

    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
    }


def summarize_results(
    rows: list[FrameROIResult],
    explained_label: str,
) -> dict:
    if not rows:
        raise ValueError("No valid frames available for ROI evaluation.")

    roi_names = list(ROI_BOXES)

    summary = {
        "n_frames_evaluated": len(rows),
        "explained_label": normalize_label(explained_label),
        "roi_definitions": ROI_BOXES,
        "specific_roi_groups": {
            key: list(value)
            for key, value in SPECIFIC_ROI_GROUPS.items()
        },
        "shared_rois": list(SHARED_ROIS),
        "roi_area_fractions": rows[0].roi_area_fractions,
        "roi_fraction_stats": {},
        "roi_area_norm_stats": {},
        "pain_specific_area_norm_score": mean_std([
            row.pain_specific_area_norm_score
            for row in rows
        ]),
        "disgust_specific_area_norm_score": mean_std([
            row.disgust_specific_area_norm_score
            for row in rows
        ]),
        "shared_area_norm_score": mean_std([
            row.shared_area_norm_score
            for row in rows
        ]),
        "expected_specific_area_norm_score": mean_std([
            row.expected_specific_area_norm_score
            for row in rows
        ]),
        "alternative_specific_area_norm_score": mean_std([
            row.alternative_specific_area_norm_score
            for row in rows
        ]),
        "expected_minus_alternative_area_norm": mean_std([
            row.expected_minus_alternative_area_norm
            for row in rows
        ]),
    }

    for roi in roi_names:
        summary["roi_fraction_stats"][roi] = mean_std([
            row.roi_fractions[roi]
            for row in rows
        ])
        summary["roi_area_norm_stats"][roi] = mean_std([
            row.roi_area_norm[roi]
            for row in rows
        ])

    return summary


def write_frame_csv(
    rows: list[FrameROIResult],
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    roi_names = list(ROI_BOXES)

    fieldnames = [
        "frame_index_0based",
        "frame_position_1based",
        "frame_path",
        "frame_cam_sum",
        "pain_specific_area_norm_score",
        "disgust_specific_area_norm_score",
        "shared_area_norm_score",
        "expected_specific_area_norm_score",
        "alternative_specific_area_norm_score",
        "expected_minus_alternative_area_norm",
    ]

    fieldnames += [
        f"roi_fraction__{name}"
        for name in roi_names
    ]
    fieldnames += [
        f"roi_area_fraction__{name}"
        for name in roi_names
    ]
    fieldnames += [
        f"roi_area_norm__{name}"
        for name in roi_names
    ]
    fieldnames += [
        f"roi_raw_sum__{name}"
        for name in roi_names
    ]

    with open(
        out_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for result in rows:
            row = {
                "frame_index_0based":
                    result.frame_index_0based,
                "frame_position_1based":
                    result.frame_position_1based,
                "frame_path":
                    result.frame_path,
                "frame_cam_sum":
                    result.frame_cam_sum,
                "pain_specific_area_norm_score":
                    result.pain_specific_area_norm_score,
                "disgust_specific_area_norm_score":
                    result.disgust_specific_area_norm_score,
                "shared_area_norm_score":
                    result.shared_area_norm_score,
                "expected_specific_area_norm_score":
                    result.expected_specific_area_norm_score,
                "alternative_specific_area_norm_score":
                    result.alternative_specific_area_norm_score,
                "expected_minus_alternative_area_norm":
                    result.expected_minus_alternative_area_norm,
            }

            row.update({
                f"roi_fraction__{key}": value
                for key, value in result.roi_fractions.items()
            })
            row.update({
                f"roi_area_fraction__{key}": value
                for key, value
                in result.roi_area_fractions.items()
            })
            row.update({
                f"roi_area_norm__{key}": value
                for key, value in result.roi_area_norm.items()
            })
            row.update({
                f"roi_raw_sum__{key}": value
                for key, value in result.roi_raw_sums.items()
            })

            writer.writerow(row)


def write_summary_json(
    summary: dict,
    metadata: dict,
    outputs: dict,
    out_path: str,
) -> None:
    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "metadata": metadata,
                "summary": summary,
                "outputs": outputs,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )


def write_summary_csv(
    summary: dict,
    out_path: str,
) -> None:
    rows = []

    for roi, stats in summary["roi_area_norm_stats"].items():
        rows.append({
            "metric": f"roi_area_norm__{roi}",
            "mean": stats["mean"],
            "std": stats["std"],
        })

    for key in (
        "pain_specific_area_norm_score",
        "disgust_specific_area_norm_score",
        "shared_area_norm_score",
        "expected_specific_area_norm_score",
        "alternative_specific_area_norm_score",
        "expected_minus_alternative_area_norm",
    ):
        stats = summary[key]
        rows.append({
            "metric": key,
            "mean": stats["mean"],
            "std": stats["std"],
        })

    with open(
        out_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["metric", "mean", "std"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    sample = prepare_xai_sample(
        config_path=args.config,
        video_id=args.video_id,
        split=args.split,
        device_override=args.device,
    )

    target_class = resolve_target_class(
        args.target_class,
        sample.pred_idx,
    )
    explained_label = LABEL_MAP[target_class]

    gradcam_result = VAEGradCAM(sample.model)(
        video=sample.video_input,
        target_class=target_class,
        mask=sample.mask,
    )
    cam = gradcam_result["cam"][0]

    valid_indices = valid_frame_indices(
        sample.mask,
        cam.shape[0],
    )

    units = build_cam_units(
        cam=cam,
        selected_paths=sample.selected_paths,
        valid_indices=valid_indices,
    )

    rows = evaluate_cam_units(
        units,
        explained_label,
    )

    summary = summarize_results(
        rows,
        explained_label=explained_label,
    )

    prefix = args.out_prefix or sample.video_id
    out_dir = os.path.join(
        sample.base_dir,
        "au_spatial",
    )
    os.makedirs(out_dir, exist_ok=True)

    frame_csv = os.path.join(
        out_dir,
        f"{prefix}_gradcam_roi_frames.csv",
    )
    summary_json = os.path.join(
        out_dir,
        f"{prefix}_gradcam_roi_summary.json",
    )
    summary_csv = os.path.join(
        out_dir,
        f"{prefix}_gradcam_roi_summary.csv",
    )

    actual_label = infer_actual_label(sample.video_id)

    metadata = base_metadata(sample, args.config)
    metadata.update({
        "xai_mode": "gradcam_roi_spatial_plausibility",
        "target_class": target_class,
        "target_label": normalize_label(explained_label),
        "actual_label": actual_label,
        "prediction_correct": (
            actual_label == normalize_label(sample.pred_label)
            if actual_label is not None
            else None
        ),
        "frames_mode": "all_valid_frames",
        "area_normalization": (
            "roi_relevance_fraction_divided_by_"
            "relative_heatmap_roi_pixel_area"
        ),
        "au_output_type": "au_spatial",
        "au_output_dir": os.path.abspath(out_dir),
        "roi_warning": (
            "Fixed broad ROIs are spatial plausibility references "
            "on cropped face images, not pixel-level AU masks."
        ),
    })

    outputs = {
        "frame_csv": os.path.abspath(frame_csv),
        "summary_json": os.path.abspath(summary_json),
        "summary_csv": os.path.abspath(summary_csv),
    }

    write_frame_csv(rows, frame_csv)
    write_summary_csv(summary, summary_csv)
    write_summary_json(
        summary,
        metadata,
        outputs,
        summary_json,
    )

    index_path = os.path.join(
        os.path.dirname(
            os.path.dirname(sample.base_dir)
        ),
        "xai_index.csv",
    )

    append_xai_index(
        {
            "video_id": sample.video_id,
            "model_name": sample.model_name,
            "split": sample.split,
            "xai_mode": "gradcam_roi_spatial_plausibility",
            "target_class": target_class,
            "target_label": normalize_label(explained_label),
            "n_frames_evaluated": len(rows),
            "pain_specific_area_norm_score_mean":
                summary[
                    "pain_specific_area_norm_score"
                ]["mean"],
            "disgust_specific_area_norm_score_mean":
                summary[
                    "disgust_specific_area_norm_score"
                ]["mean"],
            "shared_area_norm_score_mean":
                summary[
                    "shared_area_norm_score"
                ]["mean"],
            "expected_minus_alternative_area_norm_mean":
                summary[
                    "expected_minus_alternative_area_norm"
                ]["mean"],
            "frame_csv": os.path.abspath(frame_csv),
            "summary_json": os.path.abspath(summary_json),
        },
        index_path,
    )

    print(
        f"[OK] Spatial ROI results: {summary_json}"
    )
    print(
        f"[INFO] Valid frames: {len(valid_indices)}"
    )
    print(
        f"[INFO] Evaluated frames: {len(rows)}"
    )


if __name__ == "__main__":
    main()
