import csv
import json
import os
import re
import sys
from dataclasses import dataclass
from glob import glob

import torch
import torch.nn as nn
import yaml
import pandas as pd
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.frame_indexing import select_even_frames_per_video
from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE

from src.transformer.model.temporal_transformer_classifier import TemporalTransformerClassifier

from src.hybrid.model.vae_transformer import VAETransformerModel

LABEL_MAP = {0: "pain", 1: "ekel"}


class HybridModelFrozen(nn.Module):
    def __init__(self, vae_model: nn.Module, transformer_model: nn.Module, feature_type: str = "mu"):
        super().__init__()
        self.vae_model = vae_model
        self.transformer_model = transformer_model
        self.feature_type = feature_type

    def encode_video(self, video_input: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = video_input.shape
        x = video_input.reshape(b * t, c, h, w)

        if self.feature_type == "mu":
            feat, _ = self.vae_model.encode(x)
        elif self.feature_type == "fc":
            h_enc = self.vae_model.encoder(x)
            h_enc = torch.flatten(h_enc, start_dim=1)
            feat = self.vae_model.fc(h_enc)
        else:
            raise ValueError(f"Unknown feature_type: {self.feature_type}")

        return feat.reshape(b, t, -1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        seq = self.encode_video(x)
        return self.transformer_model(seq, mask=mask)


@dataclass
class XAISample:
    cfg: dict
    run_info: dict
    model: nn.Module
    device: torch.device
    video_input: torch.Tensor
    seq_input: torch.Tensor
    mask: torch.Tensor
    selected_paths: list[str]
    logits: torch.Tensor
    pred_idx: int
    pred_label: str
    model_name: str
    video_id: str
    split: str
    video_dir: str
    base_dir: str
    frames_dir: str
    ckpt_path: str


def load_config(config_path: str) -> tuple[dict, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {config_path}")

    cfg = data["config"] if "config" in data else data
    run_info = data.get("run_info", {})

    if "xai" not in cfg or cfg["xai"] is None:
        cfg["xai"] = {}
    cfg["xai"].setdefault("split", "test")
    cfg["xai"].setdefault("out_root", "data/output/xai")
    cfg["xai"].setdefault("ig_steps", 50)
    cfg["xai"].setdefault("topk", 5)

    return cfg, run_info if isinstance(run_info, dict) else {}


def build_transform(img_size: int):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def load_video_frames(
    video_dir: str,
    img_size: int,
    frames_per_video: int,
    fps: int,
    t_start: float,
    t_end: float,
    device: torch.device,
    video_id: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    if video_id is not None:
        frame_paths = sorted(glob(os.path.join(video_dir, f"{video_id}_frame_*.jpg")))
        if not frame_paths:
            frame_paths = sorted(glob(os.path.join(video_dir, "**", f"{video_id}_frame_*.jpg"), recursive=True))
    else:
        frame_paths = sorted(glob(os.path.join(video_dir, "*.jpg")))

    if not frame_paths:
        raise RuntimeError(f"No frames found in: {video_dir}")

    selected = select_even_frames_per_video(
        files=frame_paths,
        frames_per_video=frames_per_video,
        fps=fps,
        t_start=t_start,
        t_end=t_end,
    )
    if not selected:
        raise RuntimeError("No frames selected. Check time window and video length.")

    tf = build_transform(img_size)
    frames = []
    for path in selected:
        with Image.open(path) as img:
            frames.append(tf(img.convert("RGB")))

    video = torch.stack(frames, dim=0).unsqueeze(0).to(device)
    # The XAI loader does not add zero-padding here. Every tensor position
    # therefore corresponds to an actually selected model-input frame and is valid.
    mask = torch.ones((1, video.shape[1]), dtype=torch.bool, device=device)
    return video, mask, selected


def _vae_kwargs(vae_cfg: dict) -> dict:
    kwargs = {
        "in_channels": vae_cfg["in_channels"],
        "latent_dim": vae_cfg["latent_dim"],
        "hidden_dims": vae_cfg["hidden_dims"],
        "anneal_steps": 1,
        "alpha": 1.0,
        "beta": vae_cfg["beta"],
        "gamma": 1.0,
    }
    if "img_size" in vae_cfg:
        kwargs["img_size"] = vae_cfg["img_size"]
    return kwargs


def build_vae(cfg: dict, device: torch.device) -> nn.Module:
    try:
        return BetaTCVAE(**_vae_kwargs(cfg["vae"])).to(device)
    except TypeError:
        kwargs = _vae_kwargs(cfg["vae"])
        kwargs.pop("img_size", None)
        return BetaTCVAE(**kwargs).to(device)


def build_transformer(cfg: dict, device: torch.device) -> nn.Module:
    m = cfg["model"]
    return TemporalTransformerClassifier(
        input_dim=m["input_dim"],
        d_model=m["d_model"],
        nhead=m["nhead"],
        num_layers=m["num_layers"],
        dim_feedforward=m["dim_feedforward"],
        dropout=m["dropout"],
        num_classes=m["num_classes"],
        max_len=m["max_len"],
        qkv_bias=m["qkv_bias"],
        pooling=m["pooling"],
        head_layers=m["head_layers"],
    ).to(device)


def build_model(cfg: dict, device: torch.device) -> nn.Module:
    vae_model = build_vae(cfg, device)
    transformer_model = build_transformer(cfg, device)
    encoder_state = str((cfg.get("experiment") or {}).get("encoder_state", "")).strip()
    feature_type = cfg["model"].get("feature_type", "mu")

    if encoder_state == "part_unfr":
        try:
            return VAETransformerModel(
                vae_model=vae_model,
                transformer_model=transformer_model,
                feature_type=feature_type,
            ).to(device)
        except TypeError:
            model = VAETransformerModel(vae_model, transformer_model).to(device)
            model.feature_type = feature_type
            return model

    if encoder_state == "frozen":
        for p in vae_model.parameters():
            p.requires_grad_(False)
        vae_model.eval()
        return HybridModelFrozen(vae_model, transformer_model, feature_type).to(device)

    raise ValueError(f"Unknown experiment.encoder_state: {encoder_state}")


def load_checkpoint(model: nn.Module, ckpt_path: str, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    else:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def build_seq_input_from_video(model: nn.Module, video_input: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "encode_video"):
        return model.encode_video(video_input)

    if not hasattr(model, "vae_model"):
        raise ValueError("Model has neither encode_video nor vae_model.")

    b, t, c, h, w = video_input.shape
    x = video_input.reshape(b * t, c, h, w)
    feature_type = getattr(model, "feature_type", "mu")

    if feature_type == "mu":
        feat, _ = model.vae_model.encode(x)
    elif feature_type == "fc":
        h_enc = model.vae_model.encoder(x)
        h_enc = torch.flatten(h_enc, start_dim=1)
        feat = model.vae_model.fc(h_enc)
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    return feat.reshape(b, t, -1)


def assert_bce_logits(logits: torch.Tensor) -> None:
    if logits.ndim != 2 or logits.shape[1] != 1:
        raise ValueError(
            f"Expected one-logit BCE model with logits [B, 1], got {tuple(logits.shape)}. "
            "This XAI pipeline is intentionally restricted to num_classes=1."
        )


def logits_to_pred_index(logits: torch.Tensor) -> int:
    assert_bce_logits(logits)
    return int((torch.sigmoid(logits[0, 0]) > 0.5).long().item())


def pred_index_to_label(pred_idx: int) -> str:
    return LABEL_MAP.get(int(pred_idx), f"class_{pred_idx}")


def resolve_best_model_path(run_info: dict) -> str:
    path = run_info.get("best_model_path")
    if not path:
        raise ValueError("Could not find run_info.best_model_path in config.")
    return path


def build_model_name(cfg: dict) -> str:
    logging_cfg = cfg.get("logging", {})
    training_cfg = cfg.get("training", {})
    encoder_state = (cfg.get("experiment") or {}).get("encoder_state", "unknown")
    model_number = logging_cfg.get("model_number", logging_cfg.get("run_number", "unknown"))
    seed = training_cfg.get("seed", "unknown")
    return f"model{model_number}_{encoder_state}_seed{seed}"


def resolve_video_dir(cfg: dict, split: str, video_id: str) -> str:
    """
    Resolve the physical frame directory for a video.

    In K-fold runs, the logical split can be "test", while the physical frame
    directory may still be stored below train, val, or test. Therefore, this
    function checks the expected subject/core-video folders in all physical
    split directories.

    This deliberately avoids a full recursive search over frames_root, because
    that can be very slow on the full frame dataset.
    """
    frames_root = cfg["data"]["frames_root"]
    if not os.path.isabs(frames_root):
        frames_root = os.path.join(PROJECT_ROOT, frames_root)

    subject = video_id.split("_")[0]
    core_video_id = "_".join(video_id.split("_")[:2])

    physical_splits = []
    for candidate_split in [split, "train", "val", "test"]:
        if candidate_split and candidate_split not in physical_splits:
            physical_splits.append(candidate_split)

    candidates = []
    for physical_split in physical_splits:
        candidates.extend([
            os.path.join(frames_root, physical_split, subject, video_id),
            os.path.join(frames_root, physical_split, subject, core_video_id),
        ])

    for candidate in candidates:
        if not os.path.isdir(candidate):
            continue

        direct = glob(os.path.join(candidate, f"{video_id}_frame_*.jpg"))
        if direct:
            return candidate

        any_jpg = glob(os.path.join(candidate, "*.jpg"))
        if any_jpg:
            return candidate

    raise RuntimeError(
        f"No frames found for video_id={video_id}. "
        f"Tried targeted candidate directories: {candidates}. "
        "Full recursive frames_root search was intentionally disabled because it is too slow."
    )


def resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)

def make_output_dirs(cfg: dict, model_name: str, video_id: str) -> tuple[str, str]:
    out_root = cfg.get("xai", {}).get("out_root", "data/output/xai")
    out_root = resolve_path(out_root)

    base_dir = os.path.join(out_root, model_name, video_id)
    frames_dir = os.path.join(base_dir, f"{video_id}_frames")

    os.makedirs(base_dir, exist_ok=True)
    os.makedirs(frames_dir, exist_ok=True)

    return base_dir, frames_dir

def save_json(obj: dict, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def frame_time_from_path(frame_path: str, fps: int) -> tuple[int | None, float | None]:
    """
    Extract original frame number and timestamp from a frame path.

    Example:
    ..._frame_000038.jpg -> frame_number=38, time_sec=1.52 for fps=25
    """
    match = re.search(r"_frame_(\d+)\.jpg$", str(frame_path))
    if match is None:
        return None, None

    frame_number = int(match.group(1))
    time_sec = frame_number / float(fps)
    return frame_number, time_sec


def save_curve_excel(
    frame_scores: torch.Tensor,
    selected_paths: list[str],
    out_path: str,
    fps: int = 25,
) -> None:
    scores = frame_scores.detach().cpu().flatten().tolist()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    rows = []
    for i, score in enumerate(scores):
        frame_path = selected_paths[i] if i < len(selected_paths) else ""
        original_frame_number, time_sec = frame_time_from_path(frame_path, fps=fps)

        rows.append({
            "selected_frame_index_0based": i,
            "selected_frame_position_1based": i + 1,
            "original_frame_number": original_frame_number,
            "time_sec": time_sec,
            "frame_path": frame_path,
            "ig_score": float(score),
        })

    df = pd.DataFrame(rows)
    df.to_excel(out_path, index=False)


def append_xai_index(row: dict, csv_path: str) -> None:
    """
    Append one XAI result row to a shared CSV index in a schema-safe way.

    Why this function rewrites the CSV when needed
    ---------------------------------------------
    Different XAI runners write different metadata fields. The previous
    implementation used the current row keys as the DictWriter header and simply
    appended the row. That only works if *all* rows always have exactly the same
    schema and column order. As soon as different runners append different keys,
    the CSV becomes inconsistent because later rows are written under an older
    header.

    This implementation keeps the union of all seen columns, preserves the
    existing column order, appends new columns at the end, and rewrites the file
    whenever the schema expands.
    """
    csv_path = os.path.abspath(csv_path)
    parent = os.path.dirname(csv_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    row = dict(row)

    # Convenience aliases for heterogeneous callers.
    # This keeps the shared index easier to filter across different XAI modes.
    if "mode" not in row and "xai_mode" in row:
        row["mode"] = row["xai_mode"]
    if "results_path" not in row and "out_json" in row:
        row["results_path"] = row["out_json"]

    normalized_row = {}
    for key, value in row.items():
        if isinstance(value, (list, dict, tuple)):
            normalized_row[key] = json.dumps(value, ensure_ascii=False)
        elif value is None:
            normalized_row[key] = ""
        else:
            normalized_row[key] = value

    if not os.path.isfile(csv_path):
        fieldnames = list(normalized_row.keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerow(normalized_row)
        return

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        existing_fieldnames = list(reader.fieldnames or [])
        existing_rows = list(reader)

    fieldnames = list(existing_fieldnames)
    for key in normalized_row.keys():
        if key not in fieldnames:
            fieldnames.append(key)

    existing_rows.append(normalized_row)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for existing_row in existing_rows:
            completed_row = {name: existing_row.get(name, "") for name in fieldnames}
            writer.writerow(completed_row)


def prepare_xai_sample(
    config_path: str,
    video_id: str,
    split: str | None = None,
    device_override: str | None = None,
) -> XAISample:
    cfg, run_info = load_config(config_path)
    if split is not None:
        cfg["xai"]["split"] = split

    split = cfg["xai"].get("split", "test")
    device_name = device_override or cfg.get("training", {}).get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")

    model_name = build_model_name(cfg)
    base_dir, frames_dir = make_output_dirs(cfg, model_name, video_id)
    video_dir = resolve_video_dir(cfg, split, video_id)
    ckpt_path = resolve_best_model_path(run_info)

    model = build_model(cfg, device)
    model = load_checkpoint(model, ckpt_path, device)

    data_cfg = cfg["data"]
    video_input, mask, selected_paths = load_video_frames(
        video_dir=video_dir,
        img_size=data_cfg["img_size"],
        frames_per_video=data_cfg["frames_per_video"],
        fps=data_cfg["fps"],
        t_start=data_cfg["t_start"],
        t_end=data_cfg["t_end"],
        device=device,
        video_id=video_id,
    )

    seq_input = build_seq_input_from_video(model, video_input)
    with torch.no_grad():
        logits = model(video_input, mask=mask)

    pred_idx = logits_to_pred_index(logits)
    pred_label = pred_index_to_label(pred_idx)

    return XAISample(
        cfg=cfg,
        run_info=run_info,
        model=model,
        device=device,
        video_input=video_input,
        seq_input=seq_input,
        mask=mask,
        selected_paths=selected_paths,
        logits=logits,
        pred_idx=pred_idx,
        pred_label=pred_label,
        model_name=model_name,
        video_id=video_id,
        split=split,
        video_dir=video_dir,
        base_dir=base_dir,
        frames_dir=frames_dir,
        ckpt_path=ckpt_path,
    )


def base_metadata(sample: XAISample, config_path: str) -> dict:
    prob_ekel = float(torch.sigmoid(sample.logits[0, 0]).detach().cpu())
    return {
        "video_id": sample.video_id,
        "split": sample.split,
        "model_name": sample.model_name,
        "predicted_class": sample.pred_idx,
        "predicted_label": sample.pred_label,
        "logit": float(sample.logits[0, 0].detach().cpu()),
        "prob_ekel": prob_ekel,
        "prob_pain": 1.0 - prob_ekel,
        "config_path": os.path.abspath(config_path),
        "checkpoint_path": os.path.abspath(sample.ckpt_path),
        "vae_checkpoint_path": os.path.abspath(sample.cfg["vae"]["checkpoint_path"]),
        "video_dir": os.path.abspath(sample.video_dir),
        "xai_output_dir": os.path.abspath(sample.base_dir),
        "frames_output_dir": os.path.abspath(sample.frames_dir),
        "frames_per_video": sample.cfg["data"]["frames_per_video"],
        "t_start": sample.cfg["data"]["t_start"],
        "t_end": sample.cfg["data"]["t_end"],
        "fps": sample.cfg["data"]["fps"],
        "selected_frame_paths": sample.selected_paths,
    }


def progress(iterable, *args, **kwargs):
    """Small tqdm wrapper. Falls tqdm nicht installiert ist, wird normal iteriert."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, *args, **kwargs)
    except ImportError:
        return iterable


def resolve_target_class(target_arg, predicted_class: int) -> int:
    """Resolve target class for binary pain/ekel explanations."""
    if target_arg == "pred":
        return int(predicted_class)
    if target_arg in {"0", 0, "pain"}:
        return 0
    if target_arg in {"1", 1, "ekel", "disgust"}:
        return 1
    raise ValueError(f"Unsupported target_class: {target_arg}")
