"""
Generate qualitative XAI examples for one video.

The runner combines:
1. Integrated Gradients temporal attribution across the input sequence
2. Grad-CAM visualizations for selected frames
3. A ranked list of the most relevant IG frame positions

The outputs are intended for qualitative inspection and visualization.
They are separate from the quantitative faithfulness and AU-based
plausibility evaluations.
"""

import argparse
import os

import matplotlib.pyplot as plt

from src.XAI.grad_CAM.grad_CAM import VAEGradCAM
from src.XAI.integrated_gradients.integrated_gradients import (
    IntegratedGradients,
)

from src.XAI.evaluation.xai_common import (
    append_xai_index,
    base_metadata,
    prepare_xai_sample,
    save_curve_excel,
    save_json,
)
from src.XAI.xai_pipeline import explain_video_with_ig_and_gradcam

def parse_args():
    parser = argparse.ArgumentParser(
        description="Qualitative XAI output: IG curve, top-k frames, Grad-CAM overlays."
    )
    parser.add_argument("--config", required=True, help="Path to transformer output config YAML.")
    parser.add_argument("--video_id", required=True, help="Video id, e.g. SUB000001_001.")
    parser.add_argument("--split", default=None, help="Override split from config.xai.split, e.g. test.")
    parser.add_argument("--device", default=None, help="Optional device override, e.g. cuda or cpu.")
    parser.add_argument(
        "--target_class",
        type=int,
        default=None,
        help="Optional target class: 0=pain, 1=ekel. Default: predicted class.",
    )
    parser.add_argument("--ig_steps", type=int, default=None, help="Override number of IG steps.")
    parser.add_argument("--topk", type=int, default=None, help="Override number of top frames to visualize.")
    return parser.parse_args()


def save_ig_bar_plot(frame_scores, out_path, topk_frame_positions=None, selected_paths=None, fps=25):
    scores = frame_scores.detach().cpu().flatten().tolist()
    n_frames = len(scores)

    x = list(range(1, n_frames + 1))
    topk_set = set(topk_frame_positions or [])

    plt.figure(figsize=(16, 4.8))
    ax = plt.gca()

    bars = ax.bar(x, scores, width=0.8, align="center")

    for frame_position, bar in zip(x, bars):
        if frame_position in topk_set:
            bar.set_hatch("//")
            bar.set_linewidth(1.5)

    ax.set_xlim(0.5, n_frames + 0.5)

    # Use up to 11 evenly distributed tick positions.
    # 11 ticks are useful because they include start, middle, and end.
    # These positions refer to the selected/model-input frame sequence.
    if n_frames <= 11:
        tick_positions = list(range(1, n_frames + 1))
    else:
        import numpy as np
        tick_positions = np.linspace(1, n_frames, 11)
        tick_positions = [int(round(v)) for v in tick_positions]
        tick_positions = sorted(set(tick_positions))

    ax.set_xticks(tick_positions)
    ax.set_xticklabels([str(pos) for pos in tick_positions], rotation=0)
    ax.set_xlabel("Selected frame position")
    ax.set_ylabel("IG score")
    ax.set_title("Integrated Gradients temporal attribution")

    # Add temporal axis in seconds at the top.
    # These values come from the original frame numbers in the selected frame paths.
    if selected_paths:
        import re

        def time_from_path(path):
            match = re.search(r"_frame_(\d+)\.jpg$", str(path))
            if match is None:
                return None
            return int(match.group(1)) / float(fps)

        time_labels = []
        for pos in tick_positions:
            idx = pos - 1
            if idx < len(selected_paths):
                t = time_from_path(selected_paths[idx])
                time_labels.append(f"{t:.2f}s" if t is not None else "NA")
            else:
                time_labels.append("NA")

        ax_top = ax.secondary_xaxis("top")
        ax_top.set_xticks(tick_positions)
        ax_top.set_xticklabels(time_labels, rotation=0)
        ax_top.set_xlabel("Time in original video")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    args = parse_args()
    sample = prepare_xai_sample(
        args.config,
        args.video_id,
        split=args.split,
        device_override=args.device,
    )

    ig_steps = args.ig_steps or int(sample.cfg["xai"].get("ig_steps", 50))
    topk = args.topk or int(sample.cfg["xai"].get("topk", 5))
    target_class = sample.pred_idx if args.target_class is None else int(args.target_class)

    ig_extractor = IntegratedGradients(sample.model.transformer_model)
    gradcam_extractor = VAEGradCAM(sample.model)

    result = explain_video_with_ig_and_gradcam(
        ig_extractor=ig_extractor,
        gradcam_extractor=gradcam_extractor,
        seq_input=sample.seq_input,
        video_input=sample.video_input,
        target=target_class,
        mask=sample.mask,
        ig_steps=ig_steps,
        topk=topk,
        out_dir=sample.frames_dir,
        save_prefix=sample.video_id,
        selected_paths=sample.selected_paths,
        fps=int(sample.cfg["data"]["fps"]),
    )

    frame_scores = result["frame_scores"][0]
    topk_indices_0based = result["topk_indices"][0].detach().cpu().tolist()
    topk_frame_positions = [idx + 1 for idx in topk_indices_0based]
    topk_scores = result["topk_scores"][0].detach().cpu().tolist()

    ig_curve_xlsx_path = os.path.join(sample.base_dir, f"{sample.video_id}_ig_curve.xlsx")
    ig_curve_png_path = os.path.join(sample.base_dir, f"{sample.video_id}_ig_curve.png")

    save_curve_excel(
        frame_scores=frame_scores,
        selected_paths=sample.selected_paths,
        out_path=ig_curve_xlsx_path,
        fps=int(sample.cfg["data"]["fps"]),
    )

    save_ig_bar_plot(
        frame_scores=frame_scores,
        out_path=ig_curve_png_path,
        topk_frame_positions=topk_frame_positions,
        selected_paths=sample.selected_paths,
        fps=int(sample.cfg["data"]["fps"]),
    )

    metadata = base_metadata(sample, args.config)
    metadata.update({
        "xai_mode": "qualitative",
        "target_class": target_class,
        "ig_steps": ig_steps,
        "topk": topk,
        "ig_completeness_delta": result["delta"].detach().cpu().tolist(),

        "topk_indices_0based": topk_indices_0based,
        "topk_frame_positions": topk_frame_positions,

        "topk_scores": [float(x) for x in topk_scores],
        "xai_video_path": os.path.join(sample.base_dir, f"{sample.video_id}_result.mp4"),
        "ig_curve_xlsx": ig_curve_xlsx_path,
        "ig_curve_png": ig_curve_png_path,
    })

    out_json = os.path.join(sample.base_dir, f"{sample.video_id}_xai_qualitative.json")
    save_json(metadata, out_json)

    append_xai_index(
        {
            "video_id": sample.video_id,
            "split": sample.split,
            "model_name": sample.model_name,
            "mode": "qualitative",
            "predicted_label": sample.pred_label,
            "target_class": target_class,
            "out_json": out_json,
        },
        os.path.join(os.path.dirname(os.path.dirname(sample.base_dir)), "xai_index.csv"),
    )

    print(f"[OK] qualitative XAI saved to: {sample.base_dir}")
    print(f"[OK] metadata: {out_json}")
    print(f"[OK] IG curve XLSX: {ig_curve_xlsx_path}")
    print(f"[OK] IG curve PNG: {ig_curve_png_path}")


if __name__ == "__main__":
    main()