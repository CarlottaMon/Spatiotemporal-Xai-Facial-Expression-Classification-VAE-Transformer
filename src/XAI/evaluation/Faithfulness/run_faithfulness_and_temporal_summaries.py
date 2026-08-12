#!/usr/bin/env python3
"""
Batch runner for faithfulness evaluation and descriptive temporal XAI summaries.

Runs per video:
1) Faithfulness evaluation for temporal IG and spatial Grad-CAM
2) Descriptive temporal summaries for IG and Grad-CAM

Faithfulness results are written to a separate output directory.
The temporal summaries for IG and Grad-CAM remain in the original XAI model directory.
"""



from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm


DEFAULT_FAITHFULNESS_SUFFIX = "faithfulness_25frames"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run faithfulness evaluation and descriptive temporal XAI summaries."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to transformer config YAML.",
    )
    parser.add_argument(
        "--predictions",
        required=True,
        help="Path to test_predictions.json.",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cuda_visible_devices",
        default=None,
        help="Example: 1",
    )
    parser.add_argument(
        "--out_root",
        default="data/output/xai",
    )
    parser.add_argument(
        "--model_name",
        required=True,
        help=(
            "Original XAI model directory name, e.g. "
            "model43_fold00_part_unfr_seed3."
        ),
    )
    parser.add_argument(
        "--faithfulness_output_model_name",
        default=None,
        help=(
            "Separate directory name for the new faithfulness results. "
            "Default: <model_name>_faithfulness_25frames."
        ),
    )
    parser.add_argument(
        "--log_dir",
        default="data/output/xai/logs",
    )

    parser.add_argument("--ig_steps", type=int, default=50)
    parser.add_argument(
        "--max_remove",
        type=int,
        default=25,
        help="Maximum number of zeroed IG embedding positions.",
    )
    parser.add_argument(
        "--gradcam_topk_frames",
        type=int,
        default=25,
        help=(
            "Number of positions selected by mean Grad-CAM activation "
            "for spatial occlusion."
        ),
    )
    parser.add_argument(
        "--spatial_top_ratio",
        type=float,
        default=0.2,
    )
    parser.add_argument(
        "--n_random_runs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--gradcam_topk",
        type=int,
        default=5,
        help=(
            "Top-k used only by the separate temporal Grad-CAM summary. "
            "This does not control faithfulness."
        ),
    )
    parser.add_argument(
        "--gradcam_threshold",
        type=float,
        default=0.03,
    )

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--only_faithfulness", action="store_true")
    parser.add_argument("--only_temporal_summary", action="store_true")

    return parser.parse_args()


def load_video_ids(predictions_path: str) -> list[str]:
    with open(predictions_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key in ("samples", "predictions", "test_predictions", "results"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break

    video_ids = sorted({
        str(row["video_id"])
        for row in data
        if isinstance(row, dict) and row.get("video_id")
    })

    if not video_ids:
        raise RuntimeError(
            f"No video_id entries found in {predictions_path}"
        )

    return video_ids


def expected_video_dir(
    out_root: str,
    output_model_name: str,
    video_id: str,
) -> Path:
    return Path(out_root) / output_model_name / video_id


def faithfulness_output_exists(
    out_root: str,
    output_model_name: str,
    video_id: str,
) -> bool:
    video_dir = expected_video_dir(
        out_root,
        output_model_name,
        video_id,
    )
    return (
        video_dir
        / f"{video_id}_xai_faithfulness.json"
    ).exists()


def temporal_outputs_exist(
    out_root: str,
    model_name: str,
    video_id: str,
) -> bool:
    video_dir = expected_video_dir(
        out_root,
        model_name,
        video_id,
    )

    return (
        (video_dir / f"{video_id}_ig_temporal.xlsx").exists()
        and
        (video_dir / f"{video_id}_gradcam_temporal.xlsx").exists()
    )


def requested_outputs_exist(
    args: argparse.Namespace,
    faithfulness_output_model_name: str,
    video_id: str,
) -> bool:
    faithfulness_exists = faithfulness_output_exists(
        out_root=args.out_root,
        output_model_name=faithfulness_output_model_name,
        video_id=video_id,
    )
    temporal_exists = temporal_outputs_exist(
        out_root=args.out_root,
        model_name=args.model_name,
        video_id=video_id,
    )

    if args.only_faithfulness:
        return faithfulness_exists

    if args.only_temporal_summary:
        return temporal_exists

    return faithfulness_exists and temporal_exists


def run_command(
    cmd: list[str],
    env: dict,
    log_path: Path,
) -> int:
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

    return result.returncode


def safe_log_prefix(name: str) -> str:
    return "".join(
        character
        if character.isalnum() or character in {"_", "-", "."}
        else "_"
        for character in name
    )


def main() -> None:
    args = parse_args()

    if args.only_faithfulness and args.only_temporal_summary:
        raise ValueError(
            "Use either --only_faithfulness or "
            "--only_temporal_summary, not both."
        )

    faithfulness_output_model_name = (
        args.faithfulness_output_model_name.strip()
        if (
            args.faithfulness_output_model_name is not None
            and args.faithfulness_output_model_name.strip()
        )
        else f"{args.model_name}_{DEFAULT_FAITHFULNESS_SUFFIX}"
    )

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    log_prefix = safe_log_prefix(
        faithfulness_output_model_name
        if not args.only_temporal_summary
        else args.model_name
    )

    done_log = log_dir / f"{log_prefix}_non_au_done.log"
    error_log = log_dir / f"{log_prefix}_non_au_errors.log"
    faithfulness_log = (
        log_dir / f"{log_prefix}_non_au_faithfulness.log"
    )
    temporal_log = (
        log_dir / f"{log_prefix}_non_au_temporal_summary.log"
    )

    env = os.environ.copy()

    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(
            args.cuda_visible_devices
        )

    video_ids = load_video_ids(args.predictions)

    if args.limit is not None:
        video_ids = video_ids[:args.limit]

    print(f"[INFO] Number of videos: {len(video_ids)}")
    print(f"[INFO] Config: {args.config}")
    print(f"[INFO] Predictions: {args.predictions}")
    print(f"[INFO] Original model directory: {args.model_name}")
    print(
        "[INFO] Faithfulness output directory: "
        f"{faithfulness_output_model_name}"
    )
    print(f"[INFO] Device argument: {args.device}")
    print(
        "[INFO] CUDA_VISIBLE_DEVICES: "
        f"{env.get('CUDA_VISIBLE_DEVICES', '<not set>')}"
    )
    print(f"[INFO] Logs: {log_dir}")
    print(f"[INFO] skip_existing: {args.skip_existing}")

    n_done = 0
    n_skipped = 0
    n_failed = 0

    for video_id in tqdm(
        video_ids,
        desc="Faithfulness + temporal summaries",
        unit="video",
    ):
        if (
            args.skip_existing
            and requested_outputs_exist(
                args=args,
                faithfulness_output_model_name=(
                    faithfulness_output_model_name
                ),
                video_id=video_id,
            )
        ):
            n_skipped += 1
            continue

        ok = True

        if not args.only_temporal_summary:
            cmd_faithfulness = [
                sys.executable,
                "-m",
                'src.XAI.evaluation.Faithfulness.run_faithfulness',
                "--config",
                args.config,
                "--video_id",
                video_id,
                "--split",
                args.split,
                "--device",
                args.device,
                "--ig_steps",
                str(args.ig_steps),
                "--max_remove",
                str(args.max_remove),
                "--gradcam_topk_frames",
                str(args.gradcam_topk_frames),
                "--spatial_top_ratio",
                str(args.spatial_top_ratio),
                "--n_random_runs",
                str(args.n_random_runs),
                "--output_model_name",
                faithfulness_output_model_name,
            ]

            return_code = run_command(
                cmd_faithfulness,
                env=env,
                log_path=faithfulness_log,
            )

            if return_code != 0:
                ok = False
                n_failed += 1

                with open(
                    error_log,
                    "a",
                    encoding="utf-8",
                ) as file:
                    file.write(
                        "[ERROR] faithfulness failed for "
                        f"{video_id}, "
                        f"return_code={return_code}\n"
                    )

        if ok and not args.only_faithfulness:
            cmd_gradcam = [
                sys.executable,
                "-m",
                'src.XAI.evaluation.run_temporal_summary_IG_Grad_CAM',
                "--config",
                args.config,
                "--video_id",
                video_id,
                "--split",
                args.split,
                "--device",
                args.device,
                "--target_class",
                "pred",
                "--topk",
                str(args.gradcam_topk),
                "--gradcam_threshold",
                str(args.gradcam_threshold),
            ]

            return_code = run_command(
                cmd_gradcam,
                env=env,
                log_path=temporal_log,
            )

            if return_code != 0:
                ok = False
                n_failed += 1

                with open(
                    error_log,
                    "a",
                    encoding="utf-8",
                ) as file:
                    file.write(
                        "[ERROR] temporal summary failed for "
                        f"{video_id}, "
                        f"return_code={return_code}\n"
                    )

        if ok:
            n_done += 1

            with open(
                done_log,
                "a",
                encoding="utf-8",
            ) as file:
                file.write(f"[OK] {video_id}\n")

        tqdm.write(
            "[STATUS] "
            f"done={n_done}, "
            f"skipped={n_skipped}, "
            f"failed={n_failed}, "
            f"current={video_id}"
        )

    print("[INFO] Finished.")
    print(
        f"[INFO] done={n_done}, "
        f"skipped={n_skipped}, "
        f"failed={n_failed}"
    )
    print(f"[INFO] done_log={done_log}")
    print(f"[INFO] error_log={error_log}")


if __name__ == "__main__":
    main()
