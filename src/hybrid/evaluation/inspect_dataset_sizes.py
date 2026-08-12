"""
Inspect dataset sizes used by the VAE and Transformer experiments

Workflow:
- Count videos and class distributions for the VAE training setups
- Estimate the number of frames used by each separately trained VAE variant
- Scan Transformer experiment configurations
- Distinguish between precomputed feature sequences and frame-based inputs
- Reconstruct the number of videos and average sequence lengths for
  train, validation, and test splits
- Calculate the corresponding total number of Transformer input frames
- Save separate VAE and Transformer summaries to one Excel workbook

The script is intended for dataset documentation and consistency checks
"""

import os
import sys
from glob import glob
from collections import Counter

import torch
import pandas as pd
import yaml
from torchvision import transforms

PROJECT_ROOT = "/home/monath/ma-carlotta-monath"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.hybrid.data.frames.frame_sequence_dataset import FrameSequenceDataset

# --------------------------------------------------
# PATHS
# --------------------------------------------------

FRAMES_FACES_ROOT = os.path.join(PROJECT_ROOT, "data", "frames_faces")

TRANSFORMER_OUTPUT_ROOTS = [
    os.path.join(PROJECT_ROOT, "data", "output", "transformer", "transformer_model", "frozen"),
    os.path.join(PROJECT_ROOT, "data", "output", "transformer", "transformer_model", "part_unfr"),
]

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUT_XLSX = os.path.join(OUTPUT_DIR, "dataset_summary_clean.xlsx")


# --------------------------------------------------
# VAE CONFIG
# only REAL / separately trained VAE models
# --------------------------------------------------

VAE_MODELS = [
    {
        "vae_name": "vae_model_3",
        "vae_mode": "raw_frames",
        "frames_per_video": 250,
        "t_start": 1.5,
        "t_end": 11.5,
        "note": "VAE trained on 1.5-11.5s window",
    },
    {
        "vae_name": "vae_model_11",
        "vae_mode": "temporal_triplet",
        "frames_per_video": 1,
        "t_start": 6.0,
        "t_end": 6.0,
        "note": "Triplet VAE; 1 frame at second 6",
    },
    {
        "vae_name": "vae_model_14",
        "vae_mode": "temporal_triplet",
        "frames_per_video": 40,
        "t_start": 1.5,
        "t_end": 8.5,
        "note": "Triplet VAE; 40 frames per video",
    },
    {
        "vae_name": "vae_model_18",
        "vae_mode": "temporal_triplet",
        "frames_per_video": 40,
        "t_start": 1.5,
        "t_end": 8.5,
        "note": "Triplet VAE; different-person setup; 40 frames per video",
    },
]


# --------------------------------------------------
# HELPERS
# --------------------------------------------------

def label_from_filename(path: str) -> str:
    name = os.path.basename(path)
    stem = os.path.splitext(name)[0]
    parts = stem.split("_")

    if "ekel" in parts and "bild" in parts:
        return "ekel"

    if "no_pain" in parts or ("no" in parts and "pain" in parts):
        return "unknown"

    if "druck" in parts and "pain" in parts:
        return "pain"

    return "unknown"


def resolve_project_path(path_value: str | None, split: str | None = None) -> str | None:
    if path_value is None:
        return None

    if os.path.isabs(path_value):
        path_resolved = path_value
    else:
        path_resolved = os.path.join(PROJECT_ROOT, path_value)

    if split is not None:
        path_resolved = os.path.join(path_resolved, split)

    return path_resolved


def normalize_base_vae_name(name: str | None) -> str | None:
    if name is None:
        return None

    mapping = {
        "vae_model_03": "vae_model_3",
    }
    return mapping.get(name, name)


def count_video_dirs(split_root: str) -> dict:
    label_counter = Counter()
    total = 0

    for subject_dir in sorted(glob(os.path.join(split_root, "*"))):
        if not os.path.isdir(subject_dir):
            continue

        for video_dir in sorted(glob(os.path.join(subject_dir, "*"))):
            if not os.path.isdir(video_dir):
                continue

            jpgs = glob(os.path.join(video_dir, "*.jpg"))
            if not jpgs:
                continue

            total += 1
            label = label_from_filename(jpgs[0])
            label_counter[label] += 1

    return {
        "videos_total": total,
        "videos_pain": label_counter["pain"],
        "videos_ekel": label_counter["ekel"],
        "videos_unknown": label_counter["unknown"],
    }


def count_frames_from_video_counts(video_stats: dict, frames_per_video: int, include_unknown: bool) -> dict:
    frames_pain = video_stats["videos_pain"] * frames_per_video
    frames_ekel = video_stats["videos_ekel"] * frames_per_video
    frames_unknown = video_stats["videos_unknown"] * frames_per_video if include_unknown else 0

    return {
        "frames_total": frames_pain + frames_ekel + frames_unknown,
        "frames_pain": frames_pain,
        "frames_ekel": frames_ekel,
        "frames_unknown": frames_unknown,
    }


def make_empty_transform():
    return transforms.Compose([])


# --------------------------------------------------
# SHEET 1: VAE SUMMARY
# --------------------------------------------------

def build_vae_row(split_root: str, cfg: dict, split: str) -> dict:
    video_stats = count_video_dirs(split_root)

    include_unknown = cfg["vae_mode"] == "raw_frames"
    used_videos_total = (
        video_stats["videos_total"]
        if include_unknown
        else video_stats["videos_pain"] + video_stats["videos_ekel"]
    )
    used_videos_unknown = video_stats["videos_unknown"] if include_unknown else 0

    frame_stats = count_frames_from_video_counts(
        video_stats=video_stats,
        frames_per_video=cfg["frames_per_video"],
        include_unknown=include_unknown,
    )

    return {
        "vae_name": cfg["vae_name"],
        "split": split,
        "vae_mode": cfg["vae_mode"],
        "frames_per_video": cfg["frames_per_video"],
        "t_start": cfg["t_start"],
        "t_end": cfg["t_end"],
        "note": cfg["note"],
        "videos_total": used_videos_total,
        "videos_pain": video_stats["videos_pain"],
        "videos_ekel": video_stats["videos_ekel"],
        "videos_unknown": used_videos_unknown,
        "frames_total": frame_stats["frames_total"],
        "frames_pain": frame_stats["frames_pain"],
        "frames_ekel": frame_stats["frames_ekel"],
        "frames_unknown": frame_stats["frames_unknown"],
    }


def build_vae_summary() -> pd.DataFrame:
    rows = []

    for cfg in VAE_MODELS:
        for split in ["train", "val", "test"]:
            split_root = os.path.join(FRAMES_FACES_ROOT, split)
            rows.append(build_vae_row(split_root, cfg, split))

    df = pd.DataFrame(rows)

    cols = [
        "vae_name",
        "split",
        "vae_mode",
        "frames_per_video",
        "t_start",
        "t_end",
        "note",
        "videos_total",
        "videos_pain",
        "videos_ekel",
        "videos_unknown",
        "frames_total",
        "frames_pain",
        "frames_ekel",
        "frames_unknown",
    ]
    return df[cols]


# --------------------------------------------------
# SHEET 2: TRANSFORMER SUMMARY
# --------------------------------------------------

def count_feature_sequences(feature_split_root: str) -> dict:
    files = sorted(glob(os.path.join(feature_split_root, "*.pt")))

    label_counter = Counter()
    seq_lengths = []

    for fp in files:
        try:
            obj = torch.load(fp, map_location="cpu")
        except Exception:
            continue

        y = obj.get("y", None)
        if y is not None:
            y = int(y)
            if y == 0:
                label_counter["pain"] += 1
            elif y == 1:
                label_counter["ekel"] += 1

        x = obj.get("x", None)
        if x is None:
            x = obj.get("mu", None)

        if x is not None and hasattr(x, "shape") and len(x.shape) > 0:
            seq_lengths.append(int(x.shape[0]))

    return {
        "videos_total": len(files),
        "videos_pain": label_counter["pain"],
        "videos_ekel": label_counter["ekel"],
        "avg_seq_len": round(sum(seq_lengths) / len(seq_lengths), 2) if seq_lengths else None,
    }


def count_frame_sequences(frames_root_split: str, frames_per_video: int, fps: int, t_start: float, t_end: float) -> dict:
    ds = FrameSequenceDataset(
        root_dir=frames_root_split,
        transform=make_empty_transform(),
        frames_per_video=frames_per_video,
        fps=fps,
        t_start=t_start,
        t_end=t_end,
    )

    label_counter = Counter()
    seq_lengths = []

    for paths, y in ds.samples:
        if y == 0:
            label_counter["pain"] += 1
        elif y == 1:
            label_counter["ekel"] += 1
        seq_lengths.append(len(paths))

    return {
        "videos_total": len(ds.samples),
        "videos_pain": label_counter["pain"],
        "videos_ekel": label_counter["ekel"],
        "avg_seq_len": round(sum(seq_lengths) / len(seq_lengths), 2) if seq_lengths else None,
    }


def find_transformer_output_configs():
    config_paths = []
    for root in TRANSFORMER_OUTPUT_ROOTS:
        config_paths.extend(glob(os.path.join(root, "**", "*_config.yaml"), recursive=True))
    return sorted(config_paths)


def load_yaml(path: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        return None


def infer_transformer_model_name(cfg_obj: dict, config_path: str) -> str:
    run_info = cfg_obj.get("run_info", {})
    best_model_path = run_info.get("best_model_path", None)

    if best_model_path:
        return os.path.basename(os.path.dirname(best_model_path))

    return os.path.basename(os.path.dirname(config_path))


def build_transformer_row(cfg_obj: dict, config_path: str, split: str) -> dict:
    cfg = cfg_obj.get("config", cfg_obj)

    data_cfg = cfg.get("data", {})
    vae_cfg = cfg.get("vae", {})
    logging_cfg = cfg.get("logging", {})
    exp_cfg = cfg.get("experiment", {})
    model_cfg = cfg.get("model", {})

    transformer_model = infer_transformer_model_name(cfg_obj, config_path)
    model_number = logging_cfg.get("model_number", None)
    base_vae = normalize_base_vae_name(vae_cfg.get("model_name", None))
    encoder_state = exp_cfg.get("encoder_state", None)

    frames_per_video = data_cfg.get("frames_per_video", None)
    fps = data_cfg.get("fps", 25)
    t_start = data_cfg.get("t_start", None)
    t_end = data_cfg.get("t_end", None)

    mu_root = data_cfg.get("mu_root", None)
    frames_root = data_cfg.get("frames_root", None)

    feature_type = model_cfg.get("feature_type", None)

    if feature_type is None and encoder_state == "frozen":
        feature_type = "mu"

    if feature_type is None and encoder_state == "part_unfr":
        feature_type = "mu"

    if mu_root:
        input_source = "feature_sequence"
        feature_split_root = resolve_project_path(mu_root, split)
        stats = count_feature_sequences(feature_split_root)

    elif frames_root:
        input_source = "frame_sequence"
        frames_root_split = resolve_project_path(frames_root, split)
        stats = count_frame_sequences(
            frames_root_split=frames_root_split,
            frames_per_video=frames_per_video,
            fps=fps,
            t_start=t_start,
            t_end=t_end,
        )

    else:
        input_source = None
        stats = {
            "videos_total": None,
            "videos_pain": None,
            "videos_ekel": None,
            "avg_seq_len": None,
        }
    # compute total frames seen by transformer
    if input_source == "feature_sequence":
        seq_len = stats["avg_seq_len"]
    elif input_source == "frame_sequence":
        seq_len = frames_per_video
    else:
        seq_len = None

    if seq_len is not None and stats["videos_total"] is not None:
        total_frames = int(seq_len * stats["videos_total"])
    else:
        total_frames = None
        
    return {
        "transformer_model": transformer_model,
        "model_number": model_number,
        "base_vae": base_vae,
        "encoder_state": encoder_state,
        "split": split,
        "input_source": input_source,
        "feature_type": feature_type,
        "frames_per_video": frames_per_video,
        "t_start": t_start,
        "t_end": t_end,
        "videos_total": stats["videos_total"],
        "videos_pain": stats["videos_pain"],
        "videos_ekel": stats["videos_ekel"],
        "avg_seq_len": stats["avg_seq_len"],
        "total_frames": total_frames,
    }


def build_transformer_summary() -> pd.DataFrame:
    rows = []

    for config_path in find_transformer_output_configs():
        cfg_obj = load_yaml(config_path)
        if cfg_obj is None:
            continue

        for split in ["train", "val", "test"]:
            rows.append(build_transformer_row(cfg_obj, config_path, split))

    df = pd.DataFrame(rows)

    cols = [
        "transformer_model",
        "model_number",
        "base_vae",
        "encoder_state",
        "split",
        "input_source",
        "feature_type",
        "total_frames",
        "frames_per_video",
        "t_start",
        "t_end",
        "videos_total",
        "videos_pain",
        "videos_ekel",
        "avg_seq_len",
    ]
    return df[cols]


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    df_vae = build_vae_summary()
    df_transformer = build_transformer_summary()

    print("\n===== VAE SUMMARY =====\n")
    print(df_vae.to_string(index=False))

    print("\n===== TRANSFORMER SUMMARY =====\n")
    print(df_transformer.to_string(index=False))

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        df_vae.to_excel(writer, sheet_name="VAE_Summary", index=False)
        df_transformer.to_excel(writer, sheet_name="Transformer_Summary", index=False)

    print(f"\nExcel saved to: {OUT_XLSX}")


if __name__ == "__main__":
    main()