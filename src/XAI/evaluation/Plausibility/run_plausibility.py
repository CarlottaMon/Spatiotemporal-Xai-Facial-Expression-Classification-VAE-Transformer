#!/usr/bin/env python3
"""
Batch runner for AU-based XAI plausibility evaluation.

Per video, this runs:

1) Spatial AU plausibility:
   Grad-CAM ROI/AU comparison
   -> <video_id>/au_spatial/

2) Temporal AU plausibility:
   IG-AU intensity evaluation
   -> <video_id>/au_temporal/

Assumes that descriptive temporal summaries already exist:
   <video_id>/<video_id>_ig_temporal.xlsx
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AU-based XAI batch evaluation.")

    parser.add_argument("--config", required=True, help="Path to transformer config YAML.")
    parser.add_argument("--predictions", required=True, help="Path to test_predictions.json.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cuda_visible_devices", default=None, help="Example: 1")

    parser.add_argument("--out_root", default="data/output/xai")
    parser.add_argument(
        "--model_name",
        required=True,
        help=(
            "Name of the XAI output directory, e.g. "
            "model43_fold00_part_unfr_seed3."
        ),
    )
    parser.add_argument(
        "--au_dir",
        default="/path/to/au_annotations",
        help="Directory containing *_timeline.csv AU annotation files.",
    )
    parser.add_argument("--log_dir", default="data/output/xai/logs")

    parser.add_argument("--target_class", default="pred", choices=["pred", "pain", "ekel", "0", "1"])
    parser.add_argument("--temporal_au_mode", default="target", choices=["label", "target", "target_label", "pred", "predicted", "predicted_label", "pain", "disgust", "ekel", "pain_specific", "disgust_specific", "shared", "all_relevant"])
    parser.add_argument("--topk", type=int, default=5)

    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--t_start", type=float, default=1.5)
    parser.add_argument("--t_end", type=float, default=8.5)
    parser.add_argument("--au_step", type=float, default=0.04)

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--only_spatial", action="store_true")
    mode_group.add_argument("--only_temporal", action="store_true")
    parser.add_argument("--no_plots", action="store_true")

    return parser.parse_args()


def load_video_ids(predictions_path: str) -> list[str]:
    with open(predictions_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        for key in ["samples", "predictions", "test_predictions", "results"]:
            if key in data and isinstance(data[key], list):
                data = data[key]
                break

    video_ids = []
    for row in data:
        if isinstance(row, dict) and row.get("video_id"):
            video_ids.append(str(row["video_id"]))

    video_ids = sorted(set(video_ids))

    if not video_ids:
        raise RuntimeError(f"No video_id entries found in {predictions_path}")

    return video_ids


def core_id_from_video_id(video_id: str) -> str:
    parts = video_id.split("_")
    if len(parts) < 2:
        return video_id
    return "_".join(parts[:2])


def infer_label_from_video_id(video_id: str) -> str | None:
    text = video_id.lower()
    parts = text.split("_")

    if "no_pain" in text or ("no" in parts and "pain" in parts):
        return None

    if "ekel" in parts or "disgust" in parts:
        return "ekel"

    if "pain" in parts or "druck" in parts:
        return "pain"

    return None


def find_au_csv(au_dir: str, video_id: str) -> Path | None:
    au_root = Path(au_dir)
    core_id = core_id_from_video_id(video_id)

    if not au_root.exists():
        raise FileNotFoundError(f"AU directory does not exist: {au_root}")

    patterns = [
        f"*{core_id}*timeline.csv",
        f"*{core_id}*.csv",
    ]

    matches: list[Path] = []
    for pattern in patterns:
        matches = sorted(au_root.rglob(pattern))
        if matches:
            break

    if not matches:
        return None

    # Prefer explicit timeline files.
    timeline_matches = [p for p in matches if "timeline" in p.name.lower()]
    if timeline_matches:
        return timeline_matches[0]

    return matches[0]


def base_dir(out_root: str, model_name: str, video_id: str) -> Path:
    return Path(out_root) / model_name / video_id


def expected_spatial_outputs(out_root: str, model_name: str, video_id: str) -> list[Path]:
    d = base_dir(out_root, model_name, video_id) / "au_spatial"
    return [
        d / f"{video_id}_gradcam_roi_frames.csv",
        d / f"{video_id}_gradcam_roi_summary.json",
        d / f"{video_id}_gradcam_roi_summary.csv",
    ]


def expected_temporal_outputs(out_root: str, model_name: str, video_id: str) -> list[Path]:
    d = base_dir(out_root, model_name, video_id) / "au_temporal"
    return [
        d / f"{video_id}_ig_au_results.xlsx",
        d / f"{video_id}_ig_au_summary.json",
    ]


def block_exists(paths: list[Path]) -> bool:
    return all(p.exists() for p in paths)


def ig_temporal_path(out_root: str, model_name: str, video_id: str) -> Path:
    return base_dir(out_root, model_name, video_id) / f"{video_id}_ig_temporal.xlsx"


def run_command(cmd: list[str], env: dict, log_path: Path) -> int:
    with open(log_path, "a", encoding="utf-8") as log:
        log.write("\n" + "=" * 100 + "\n")
        log.write("COMMAND: " + " ".join(cmd) + "\n")
        log.flush()

        result = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )

        log.write(f"\nRETURN_CODE: {result.returncode}\n")
        log.flush()

    return int(result.returncode)


def safe_log_prefix(model_name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in model_name)


def main() -> None:
    args = parse_args()

    if args.only_spatial and args.only_temporal:
        raise ValueError("Use either --only_spatial or --only_temporal, not both.")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_prefix = safe_log_prefix(args.model_name)
    done_log = log_dir / f"{log_prefix}_au_done.log"
    error_log = log_dir / f"{log_prefix}_au_errors.log"
    spatial_log = log_dir / f"{log_prefix}_au_spatial.log"
    temporal_log = log_dir / f"{log_prefix}_au_temporal.log"
    skipped_log = log_dir / f"{log_prefix}_au_skipped.log"

    env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.cuda_visible_devices)

    video_ids = load_video_ids(args.predictions)
    if args.limit is not None:
        video_ids = video_ids[: args.limit]

    print(f"[INFO] Number of videos: {len(video_ids)}")
    print(f"[INFO] Config: {args.config}")
    print(f"[INFO] Predictions: {args.predictions}")
    print(f"[INFO] AU dir: {args.au_dir}")
    print(f"[INFO] out_root/model_name: {args.out_root}/{args.model_name}")
    print(f"[INFO] Device argument: {args.device}")
    print(f"[INFO] CUDA_VISIBLE_DEVICES: {env.get('CUDA_VISIBLE_DEVICES', '<not set>')}")
    print(f"[INFO] skip_existing: {args.skip_existing}")

    n_done = 0
    n_skipped = 0
    n_failed = 0
    n_missing_au = 0
    n_missing_ig = 0

    for video_id in tqdm(video_ids, desc="AU-based XAI", unit="video"):
        ok = True

        label = infer_label_from_video_id(video_id)
        if label is None:
            n_skipped += 1
            with open(skipped_log, "a", encoding="utf-8") as f:
                f.write(f"[SKIP] could not infer pain/ekel label from video_id={video_id}\n")
            continue

        au_csv = find_au_csv(args.au_dir, video_id)
        if au_csv is None:
            n_missing_au += 1
            ok = False
            with open(error_log, "a", encoding="utf-8") as f:
                f.write(f"[MISSING] missing AU CSV for {video_id} | core_id={core_id_from_video_id(video_id)}\n")

        ig_xlsx = ig_temporal_path(args.out_root, args.model_name, video_id)
        if not args.only_spatial and not ig_xlsx.exists():
            n_missing_ig += 1
            ok = False
            with open(error_log, "a", encoding="utf-8") as f:
                f.write(f"[MISSING] missing IG temporal Excel for {video_id}: {ig_xlsx}\n")

        if not ok:
            tqdm.write(
                f"[STATUS] done={n_done}, skipped={n_skipped}, failed={n_failed}, "
                f"missing_au={n_missing_au}, missing_ig={n_missing_ig}, current={video_id}"
            )
            continue

        if not args.only_temporal:
            spatial_outputs = expected_spatial_outputs(args.out_root, args.model_name, video_id)
            if args.skip_existing and block_exists(spatial_outputs):
                pass
            else:
                cmd_spatial = [
                    sys.executable,
                    "-m",
                    "src.XAI.evaluation.Plausibility.grad_CAM_ROI_AU_comparison",
                    "--config",
                    args.config,
                    "--video_id",
                    video_id,
                    "--split",
                    args.split,
                    "--device",
                    args.device,
                    "--target_class",
                    args.target_class,
                ]

                rc = run_command(cmd_spatial, env=env, log_path=spatial_log)
                if rc != 0:
                    ok = False
                    n_failed += 1
                    with open(error_log, "a", encoding="utf-8") as f:
                        f.write(f"[ERROR] AU spatial failed for {video_id}, return_code={rc}\n")

        if ok and not args.only_spatial:
            temporal_outputs = expected_temporal_outputs(args.out_root, args.model_name, video_id)
            if args.skip_existing and block_exists(temporal_outputs):
                pass
            else:
                cmd_temporal = [
                    sys.executable,
                    "-m",
                    "src.XAI.evaluation.Plausibility.run_ig_au_intensity_eval",
                    "--ig_curve",
                    str(ig_xlsx),
                    "--au_csv",
                    str(au_csv),
                    "--label",
                    label,
                    "--au_mode",
                    args.temporal_au_mode,
                    "--video_id",
                    video_id,
                    "--fps",
                    str(args.fps),
                    "--t_start",
                    str(args.t_start),
                    "--t_end",
                    str(args.t_end),
                    "--au_step",
                    str(args.au_step),
                    "--topk",
                    str(args.topk),
                    "--out_dir",
                    str(base_dir(args.out_root, args.model_name, video_id)),
                ]

                if args.no_plots:
                    cmd_temporal.append("--no_plots")

                rc = run_command(cmd_temporal, env=env, log_path=temporal_log)
                if rc != 0:
                    ok = False
                    n_failed += 1
                    with open(error_log, "a", encoding="utf-8") as f:
                        f.write(f"[ERROR] AU temporal failed for {video_id}, return_code={rc}, au_csv={au_csv}\n")

        if ok:
            n_done += 1
            with open(done_log, "a", encoding="utf-8") as f:
                f.write(f"[OK] {video_id} | label={label} | au_csv={au_csv}\n")

        tqdm.write(
            f"[STATUS] done={n_done}, skipped={n_skipped}, failed={n_failed}, "
            f"missing_au={n_missing_au}, missing_ig={n_missing_ig}, current={video_id}"
        )

    print("[INFO] Finished.")
    print(f"[INFO] done={n_done}")
    print(f"[INFO] skipped={n_skipped}")
    print(f"[INFO] failed={n_failed}")
    print(f"[INFO] missing_au={n_missing_au}")
    print(f"[INFO] missing_ig={n_missing_ig}")
    print(f"[INFO] done_log={done_log}")
    print(f"[INFO] error_log={error_log}")


if __name__ == "__main__":
    main()
