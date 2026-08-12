#!/usr/bin/env python3
"""
Visual check for fixed AU-related ROI boxes and manual adjustements for thesis.

Creates:
- individual example frames with ROI boxes
- one contact sheet with all examples
- CSV index with selected examples

No XAI computation
It only checks whether the fixed normalized ROI boxes approximately cover the intended
facial regions on MTCNN-aligned face crops.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from glob import glob
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.XAI.evaluation.xai_common import load_config, resolve_video_dir
from src.utils.frame_indexing import select_even_frames_per_video
from src.XAI.evaluation.Plausibility.grad_CAM_ROI_AU_comparison import ROI_BOXES


ROI_COLORS = {
    "brow_upper_face": (255, 80, 80),
    "eyes": (80, 180, 255),
    "nose_upper_lip": (80, 220, 120),
    "lower_mouth_chin": (255, 180, 60),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw fixed AU-related ROI boxes on example face frames")
    parser.add_argument("--config", required=True, help="Path to transformer config YAML")
    parser.add_argument("--predictions", required=True, help="Path to test_predictions.json")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out_dir", default="data/output/xai/roi_sanity_check")
    parser.add_argument("--n_examples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--frame_position",
        default="middle",
        help="Selected-frame position to visualize. Use 'middle' or a 1-based integer",
    )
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

    return sorted(set(video_ids))


def infer_label(video_id: str) -> str | None:
    text = video_id.lower()
    parts = text.split("_")

    if "no_pain" in text or ("no" in parts and "pain" in parts):
        return None
    if "ekel" in parts or "disgust" in parts:
        return "disgust"
    if "pain" in parts or "druck" in parts:
        return "pain"
    return None


def subject_from_video_id(video_id: str) -> str:
    return video_id.split("_")[0]


def choose_examples(video_ids: list[str], n_examples: int, seed: int) -> list[str]:
    """
    Choose examples from different subjects, roughly alternating pain/disgust
    """
    rng = random.Random(seed)

    rows = []
    for vid in video_ids:
        label = infer_label(vid)
        if label in {"pain", "disgust"}:
            rows.append((vid, label, subject_from_video_id(vid)))

    rng.shuffle(rows)

    selected = []
    used_subjects = set()

    wanted_order = ["pain", "disgust"] * max(1, n_examples)

    for wanted_label in wanted_order:
        if len(selected) >= n_examples:
            break

        candidates = [
            row for row in rows
            if row[1] == wanted_label and row[2] not in used_subjects and row[0] not in selected
        ]
        if not candidates:
            continue

        vid, label, subject = candidates[0]
        selected.append(vid)
        used_subjects.add(subject)

    # Fallback: fill remaining slots with any unused subject.
    if len(selected) < n_examples:
        for vid, label, subject in rows:
            if len(selected) >= n_examples:
                break
            if subject in used_subjects:
                continue
            selected.append(vid)
            used_subjects.add(subject)

    return selected


def find_frame_paths(video_dir: str, video_id: str) -> list[str]:
    frame_paths = sorted(glob(os.path.join(video_dir, f"{video_id}_frame_*.jpg")))
    if not frame_paths:
        frame_paths = sorted(glob(os.path.join(video_dir, "*.jpg")))
    if not frame_paths:
        raise RuntimeError(f"No frames found in {video_dir} for {video_id}")
    return frame_paths


def choose_frame(selected_paths: list[str], frame_position: str) -> tuple[int, str]:
    if not selected_paths:
        raise RuntimeError("No selected paths available.")

    if frame_position == "middle":
        idx = len(selected_paths) // 2
    else:
        pos = int(frame_position)
        idx = max(0, min(len(selected_paths) - 1, pos - 1))

    return idx + 1, selected_paths[idx]


def draw_roi_boxes(image_path: str, out_path: str, title: str) -> None:
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    line_width = max(2, int(round(w / 160)))

    # Title background
    title_text = title[:120]
    draw.rectangle([0, 0, w, 22], fill=(0, 0, 0))
    draw.text((5, 5), title_text, fill=(255, 255, 255), font=font)

    for roi_name, roi_info in ROI_BOXES.items():
        box = roi_info["box"]
        aus = roi_info.get("aus", [])

        x1, y1, x2, y2 = box
        px1 = int(round(x1 * w))
        py1 = int(round(y1 * h))
        px2 = int(round(x2 * w))
        py2 = int(round(y2 * h))

        color = ROI_COLORS.get(roi_name, (255, 255, 255))
        draw.rectangle([px1, py1, px2, py2], outline=color, width=line_width)

        label = roi_name
        if aus:
            label += " (" + ",".join(aus) + ")"

        # Label background
        label_x = px1
        label_y = max(24, py1 - 14)
        bbox = draw.textbbox((label_x, label_y), label, font=font)
        draw.rectangle(bbox, fill=(0, 0, 0))
        draw.text((label_x, label_y), label, fill=color, font=font)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def make_contact_sheet(image_paths: list[Path], out_path: Path, cols: int = 3) -> None:
    if not image_paths:
        return

    images = [Image.open(p).convert("RGB") for p in image_paths]
    thumb_w = 360
    thumb_h = 360

    thumbs = []
    for img in images:
        img.thumbnail((thumb_w, thumb_h))
        canvas = Image.new("RGB", (thumb_w, thumb_h), (255, 255, 255))
        x = (thumb_w - img.width) // 2
        y = (thumb_h - img.height) // 2
        canvas.paste(img, (x, y))
        thumbs.append(canvas)

    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (255, 255, 255))

    for i, img in enumerate(thumbs):
        x = (i % cols) * thumb_w
        y = (i // cols) * thumb_h
        sheet.paste(img, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def main() -> None:
    args = parse_args()

    cfg, _ = load_config(args.config)
    video_ids = load_video_ids(args.predictions)
    selected_video_ids = choose_examples(video_ids, n_examples=args.n_examples, seed=args.seed)

    data_cfg = cfg["data"]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    overlay_paths = []

    for video_id in selected_video_ids:
        label = infer_label(video_id)
        subject = subject_from_video_id(video_id)

        video_dir = resolve_video_dir(cfg, args.split, video_id)
        frame_paths = find_frame_paths(video_dir, video_id)

        selected_paths = select_even_frames_per_video(
            files=frame_paths,
            frames_per_video=int(data_cfg["frames_per_video"]),
            fps=int(data_cfg["fps"]),
            t_start=float(data_cfg["t_start"]),
            t_end=float(data_cfg["t_end"]),
        )

        selected_position, frame_path = choose_frame(selected_paths, args.frame_position)

        out_name = f"{subject}_{video_id}_pos{selected_position}_roi_boxes.png"
        out_path = out_dir / out_name

        title = f"{video_id} | label={label} | selected_pos={selected_position}"
        draw_roi_boxes(frame_path, str(out_path), title=title)

        overlay_paths.append(out_path)

        rows.append({
            "video_id": video_id,
            "subject": subject,
            "label": label,
            "selected_position_1based": selected_position,
            "frame_path": frame_path,
            "overlay_path": str(out_path),
            "video_dir": video_dir,
        })

        print(f"[OK] {video_id} -> {out_path}")

    index_path = out_dir / "roi_examples_index.csv"
    with open(index_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    contact_path = out_dir / "roi_examples_contact_sheet.png"
    make_contact_sheet(overlay_paths, contact_path, cols=3)

    print(f"[OK] CSV index: {index_path}")
    print(f"[OK] Contact sheet: {contact_path}")
    print(f"[OK] Examples: {len(overlay_paths)}")


if __name__ == "__main__":
    main()