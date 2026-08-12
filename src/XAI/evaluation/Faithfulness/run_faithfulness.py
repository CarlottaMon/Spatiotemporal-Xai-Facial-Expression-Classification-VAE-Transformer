"""
Run the perturbation-based XAI faithfulness evaluation for one video.

The evaluation covers both explanation methods:

1. Integrated Gradients (temporal faithfulness)
   Highly relevant Transformer-input frame embeddings are progressively
   replaced with zero embeddings. The resulting changes in the explained
   target score and probability are compared with random valid positions.

2. Grad-CAM (spatial faithfulness)
   Frames are selected by their mean Grad-CAM activation. Within these frames,
   highly relevant Grad-CAM pixels are masked and compared with equally sized
   random pixel regions.

By default, the predicted class is used as the explanation target. An explicit
target class can be provided with --target_class.

This runner prepares the video/model input, calls the shared faithfulness
evaluation logic, and stores the resulting JSON output and metadata in a
separate faithfulness output directory.

The sequence mask excludes padded positions from the evaluation.
"""


import argparse
import os

from src.XAI.evaluation.Faithfulness.faithfulness_core import (
    save_xai_evaluation,
    xai_faithfulness_evaluation,
)
from src.XAI.evaluation.xai_common import (
    append_xai_index,
    base_metadata,
    prepare_xai_sample,
    save_json,
)


DEFAULT_OUTPUT_SUFFIX = "faithfulness_25frames"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantitative XAI faithfulness evaluation."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to transformer output config YAML.",
    )
    parser.add_argument(
        "--video_id",
        required=True,
        help="Video id, e.g. SUB000001_001.",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Override split from config.xai.split, e.g. test.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional device override, e.g. cuda or cpu.",
    )
    parser.add_argument(
        "--target_class",
        type=int,
        default=None,
        choices=[0, 1],
        help=(
            "Optional target class: 0=pain, 1=disgust. "
            "Default: predicted class."
        ),
    )
    parser.add_argument(
        "--ig_steps",
        type=int,
        default=None,
        help="Override number of IG integration steps.",
    )
    parser.add_argument(
        "--max_remove",
        type=int,
        default=25,
        help=(
            "Maximum number of top-IG embedding positions replaced "
            "cumulatively with zero embeddings."
        ),
    )
    parser.add_argument(
        "--gradcam_topk_frames",
        type=int,
        default=25,
        help=(
            "Number of frames selected by mean Grad-CAM activation "
            "for spatial occlusion."
        ),
    )
    parser.add_argument(
        "--spatial_top_ratio",
        type=float,
        default=0.2,
        help="Fraction of highest-ranked Grad-CAM pixels masked per frame.",
    )
    parser.add_argument(
        "--n_random_runs",
        type=int,
        default=20,
        help="Number of random baseline repetitions.",
    )
    parser.add_argument(
        "--output_model_name",
        default=None,
        help=(
            "Separate output directory below the configured XAI root. "
            "Default: <source_model_name>_faithfulness_25frames."
        ),
    )
    return parser.parse_args()


def resolve_output_directory(
    sample,
    output_model_name: str | None,
) -> tuple[str, str, str]:
    """
    Resolve a separate output directory without changing model loading.

    sample.base_dir has the structure:
        <xai_root>/<source_model_name>/<video_id>

    New faithfulness outputs are written to:
        <xai_root>/<output_model_name>/<video_id>
    """
    xai_root = os.path.dirname(os.path.dirname(sample.base_dir))

    resolved_output_model_name = (
        output_model_name.strip()
        if output_model_name is not None and output_model_name.strip()
        else f"{sample.model_name}_{DEFAULT_OUTPUT_SUFFIX}"
    )

    output_dir = os.path.join(
        xai_root,
        resolved_output_model_name,
        sample.video_id,
    )
    index_path = os.path.join(
        xai_root,
        resolved_output_model_name,
        "xai_index.csv",
    )

    os.makedirs(output_dir, exist_ok=True)

    return resolved_output_model_name, output_dir, index_path


def main() -> None:
    args = parse_args()

    sample = prepare_xai_sample(
        config_path=args.config,
        video_id=args.video_id,
        split=args.split,
        device_override=args.device,
    )

    ig_steps = (
        args.ig_steps
        if args.ig_steps is not None
        else int(sample.cfg["xai"].get("ig_steps", 50))
    )

    target_class = (
        sample.pred_idx
        if args.target_class is None
        else int(args.target_class)
    )

    (
        output_model_name,
        output_dir,
        index_path,
    ) = resolve_output_directory(
        sample=sample,
        output_model_name=args.output_model_name,
    )

    results = xai_faithfulness_evaluation(
        model=sample.model,
        video_input=sample.video_input,
        seq_input=sample.seq_input,
        mask=sample.mask,
        target_class=target_class,
        ig_steps=ig_steps,
        max_remove=args.max_remove,
        gradcam_topk_frames=args.gradcam_topk_frames,
        spatial_top_ratio=args.spatial_top_ratio,
        n_random_runs=args.n_random_runs,
    )

    out_json = save_xai_evaluation(
        results=results,
        out_dir=output_dir,
        filename=f"{sample.video_id}_xai_faithfulness.json",
    )

    metadata = base_metadata(sample, args.config)
    metadata.update({
        "xai_mode": "faithfulness",
        "source_model_name": sample.model_name,
        "output_model_name": output_model_name,
        "output_dir": os.path.abspath(output_dir),
        "target_class": target_class,
        "ig_steps": ig_steps,
        "max_remove": args.max_remove,
        "gradcam_topk_frames": args.gradcam_topk_frames,
        "spatial_top_ratio": args.spatial_top_ratio,
        "n_random_runs": args.n_random_runs,
        "ig_perturbation": "replace_selected_embeddings_with_zero",
        "gradcam_frame_selection": "top_gradcam_mean_activation",
        "gradcam_pixel_perturbation": "mask_selected_pixels_with_zero",
        "results_path": os.path.abspath(out_json),
    })

    metadata_json = os.path.join(
        output_dir,
        f"{sample.video_id}_xai_faithfulness_metadata.json",
    )
    save_json(metadata, metadata_json)

    append_xai_index(
        {
            "video_id": sample.video_id,
            "split": sample.split,
            "source_model_name": sample.model_name,
            "output_model_name": output_model_name,
            "mode": "faithfulness",
            "predicted_label": sample.pred_label,
            "target_class": target_class,
            "max_remove": args.max_remove,
            "gradcam_topk_frames": args.gradcam_topk_frames,
            "spatial_top_ratio": args.spatial_top_ratio,
            "n_random_runs": args.n_random_runs,
            "out_json": os.path.abspath(out_json),
        },
        index_path,
    )

    print(f"[OK] Faithfulness results: {out_json}")
    print(f"[OK] Metadata:             {metadata_json}")
    print(f"[OK] Output directory:     {output_dir}")


if __name__ == "__main__":
    main()
