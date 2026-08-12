import argparse
import json
import os
import sys
from glob import glob
import csv

import torch
import torch.nn as nn
import yaml
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.frame_indexing import select_even_frames_per_video

from extern.models.modified_extern.betatc_vae_modified import BetaTCVAE
from src.transformer.model.temporal_transformer_classifier import TemporalTransformerClassifier
from src.hybrid.model.vae_transformer import VAETransformerModel

from src.XAI.integrated_gradients.integrated_gradients import IntegratedGradients
from src.XAI.grad_CAM.grad_CAM import VAEGradCAM
from src.XAI.xai_pipeline import explain_video_with_ig_and_gradcam
from src.XAI.evaluation.Faithfulness.faithfulness_core import xai_faithfulness_coreuation, save_xai_evaluation

class HybridModelFrozen(nn.Module):
    def __init__(self, vae_model, transformer_model, feature_type: str = "mu"):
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

    def forward(self, x, mask=None):
        feat = self.encode_video(x)
        return self.transformer_model(feat, mask=mask)


def load_config(config_path: str) -> tuple[dict, dict]:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML structure in {config_path}")

    cfg = data["config"] if "config" in data else data
    run_info = data.get("run_info", {})

    if not isinstance(cfg, dict):
        raise ValueError("Config section must be a dictionary.")

    if not isinstance(run_info, dict):
        run_info = {}

    return cfg, run_info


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
):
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
    for fp in selected:
        with Image.open(fp) as img:
            img = img.convert("RGB")
            frames.append(tf(img))

    video_tensor = torch.stack(frames, dim=0)
    video_tensor = video_tensor.unsqueeze(0).to(device)
    mask = torch.ones((1, video_tensor.shape[1]), dtype=torch.bool, device=device)

    return video_tensor, mask, selected


def build_vae(cfg: dict, device: torch.device):
    vae_cfg = cfg["vae"]
    return BetaTCVAE(
        in_channels=vae_cfg["in_channels"],
        latent_dim=vae_cfg["latent_dim"],
        hidden_dims=vae_cfg["hidden_dims"],
        anneal_steps=1,
        alpha=1.0,
        beta=vae_cfg["beta"],
        gamma=1.0,
    ).to(device)


def build_transformer(cfg: dict, device: torch.device):
    model_cfg = cfg["model"]
    return TemporalTransformerClassifier(
        input_dim=model_cfg["input_dim"],
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
        num_classes=model_cfg["num_classes"],
        max_len=model_cfg["max_len"],
        qkv_bias=model_cfg["qkv_bias"],
        pooling=model_cfg["pooling"],
        head_layers=model_cfg["head_layers"],
    ).to(device)


def build_model(cfg: dict, device: torch.device):
    vae_model = build_vae(cfg, device=device)
    transformer_model = build_transformer(cfg, device=device)

    experiment_cfg = cfg.get("experiment") or {}
    encoder_state = str(experiment_cfg.get("encoder_state", "")).strip()
    feature_type = cfg["model"].get("feature_type", "mu")

    if encoder_state == "part_unfr":
        return VAETransformerModel(
            vae_model=vae_model,
            transformer_model=transformer_model,
            feature_type=feature_type,
        ).to(device)

    if encoder_state == "frozen":
        for p in vae_model.parameters():
            p.requires_grad_(False)
        vae_model.eval()
        return HybridModelFrozen(
            vae_model=vae_model,
            transformer_model=transformer_model,
            feature_type=feature_type,
        ).to(device)

    raise ValueError(f"Unknown encoder_state: {encoder_state}")


def load_checkpoint(model: torch.nn.Module, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def build_seq_input_from_video(model: torch.nn.Module, video_input: torch.Tensor) -> torch.Tensor:
    b, t, c, h, w = video_input.shape
    x = video_input.reshape(b * t, c, h, w)

    if hasattr(model, "extract_features"):
        feat = model.extract_features(x)
        return feat.reshape(b, t, -1)

    if hasattr(model, "encode_video"):
        return model.encode_video(video_input)

    raise ValueError("Model has neither extract_features nor encode_video.")


def logits_to_pred_index(logits: torch.Tensor) -> int:
    if logits.shape[1] == 1:
        return int((torch.sigmoid(logits)[0, 0] > 0.5).long().item())

    return int(logits.argmax(dim=1)[0].item())


def pred_index_to_label(pred_idx: int) -> str:
    label_map = {
        0: "pain",
        1: "ekel",
    }
    return label_map.get(pred_idx, f"class_{pred_idx}")


def resolve_best_model_path(run_info: dict) -> str:
    best_model_path = run_info.get("best_model_path")
    if not best_model_path:
        raise ValueError("Could not find run_info.best_model_path in config.")
    return best_model_path


def ensure_default_xai(cfg: dict):
    if "xai" not in cfg or cfg["xai"] is None:
        cfg["xai"] = {
            "video_id": None,
            "split": "test",
            "out_root": "data/output/xai",
            "save_frames": True,
            "save_video": True,
            "save_json": True,
            "topk": 5,
            "ig_steps": 50,
        }

def save_metadata(metadata: dict, out_dir: str):
    with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def append_xai_index(row: dict, csv_path: str):
    file_exists = os.path.isfile(csv_path)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    with open(csv_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=row.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to saved *_config.yaml")
    parser.add_argument("--video_id", required=True, help="Video folder name, e.g. SUB000001_001")
    args = parser.parse_args()

    cfg, run_info = load_config(args.config)
    ensure_default_xai(cfg)
    cfg["xai"]["video_id"] = args.video_id

    training_cfg = cfg["training"]
    data_cfg = cfg["data"]
    xai_cfg = cfg["xai"]
    logging_cfg = cfg["logging"]
    experiment_cfg = cfg.get("experiment") or {}

    device = torch.device(training_cfg["device"] if torch.cuda.is_available() else "cpu")

    video_id = xai_cfg["video_id"]
    split = xai_cfg["split"]

    video_dir = os.path.join(
        PROJECT_ROOT,
        data_cfg["frames_root"],
        split,
        video_id.split("_")[0],
        video_id,
    )

    encoder_state = experiment_cfg.get("encoder_state", "unknown")
    model_name = f"model{logging_cfg['model_number']}_{encoder_state}_seed{training_cfg['seed']}"
    base_dir = os.path.join(
        PROJECT_ROOT,
        xai_cfg["out_root"],
        model_name,
        video_id,
    )

    frames_dir = os.path.join(base_dir, f"{video_id}_frames")

    os.makedirs(base_dir, exist_ok=True)
    if xai_cfg["save_frames"]:
        os.makedirs(frames_dir, exist_ok=True)

    ckpt_path = resolve_best_model_path(run_info)

    model = build_model(cfg, device=device)
    model = load_checkpoint(model, ckpt_path, device=device)

    video_input, mask, selected_paths = load_video_frames(
        video_dir=video_dir,
        img_size=data_cfg["img_size"],
        frames_per_video=data_cfg["frames_per_video"],
        fps=data_cfg["fps"],
        t_start=data_cfg["t_start"],
        t_end=data_cfg["t_end"],
        device=device,
    )

    seq_input = build_seq_input_from_video(model, video_input)

    with torch.no_grad():
        logits = model(video_input, mask=mask)

    pred_idx = logits_to_pred_index(logits)
    pred_label = pred_index_to_label(pred_idx)

    print("Selected frames:", len(selected_paths))
    print("Prediction index:", pred_idx)
    print("Prediction label:", pred_label)
    print(
        "Sigmoid/logits:",
        torch.sigmoid(logits).detach().cpu() if logits.shape[1] == 1 else logits.detach().cpu()
    )

    metadata = {
        "video_id": video_id,
        "split": split,
        "predicted_class": pred_idx,
        "predicted_label": pred_label,
        "model_name": model_name,
        "config_path": os.path.abspath(args.config),
        "checkpoint_path": os.path.abspath(ckpt_path),
        "vae_checkpoint_path": os.path.abspath(cfg["vae"]["checkpoint_path"]),
        "frames_root": os.path.abspath(os.path.join(PROJECT_ROOT, data_cfg["frames_root"])),
        "video_dir": os.path.abspath(video_dir),
        "xai_output_dir": os.path.abspath(base_dir),
        "frames_output_dir": os.path.abspath(frames_dir),
        "frames_per_video": data_cfg["frames_per_video"],
        "t_start": data_cfg["t_start"],
        "t_end": data_cfg["t_end"],
        "fps": data_cfg["fps"],
        "ig_steps": xai_cfg["ig_steps"],
        "topk": xai_cfg["topk"],
        "methods": ["Integrated Gradients", "Grad-CAM"],
        "selected_frame_paths": selected_paths,
    }

    save_metadata(metadata, base_dir)

    csv_path = os.path.join(
        PROJECT_ROOT,
        xai_cfg["out_root"],
        "xai_runs_index.csv",
    )

    append_xai_index(
        row={
            "model_name": model_name,
            "video_id": video_id,
            "split": split,
            "predicted_class": pred_idx,
            "predicted_label": pred_label,
            "config_path": os.path.abspath(args.config),
            "checkpoint_path": os.path.abspath(ckpt_path),
            "video_dir": os.path.abspath(video_dir),
            "output_dir": os.path.abspath(base_dir),
        },
        csv_path=csv_path,
    )

    ig_extractor = IntegratedGradients(model.transformer_model)
    gradcam_extractor = VAEGradCAM(model)
    result = explain_video_with_ig_and_gradcam(
        ig_extractor=ig_extractor,
        gradcam_extractor=gradcam_extractor,
        seq_input=seq_input,
        video_input=video_input,
        target=pred_idx,
        mask=mask,
        ig_steps=xai_cfg["ig_steps"],
        topk=xai_cfg["topk"],
        out_dir=frames_dir,
        save_prefix=video_id,
    )

    completeness_delta = result["delta"].detach().cpu()

    print("IG completeness delta:", completeness_delta)
    print("IG completeness |abs|:", completeness_delta.abs())


    if xai_cfg["save_json"]:
        summary = {
            "video_id": video_id,
            "split": split,
            "model_name": model_name,
            "checkpoint_path": ckpt_path,
            "prediction_index": pred_idx,
            "prediction_label": pred_label,
            "ig_completeness_delta": result["delta"].detach().cpu().tolist(),
            "ig_completeness_delta_abs": result["delta"].abs().detach().cpu().tolist(),
            "topk_indices": result["topk_indices"].detach().cpu().tolist(),
            "topk_scores": result["topk_scores"].detach().cpu().tolist(),
            "selected_frame_paths": selected_paths,
        }

        with open(os.path.join(base_dir, f"{video_id}_xai_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[INFO] XAI results saved to: {base_dir}")

    eval_result = xai_faithfulness_coreuation(
        model=model,
        video_input=video_input,
        seq_input=seq_input,
        mask=mask,
        target_class=pred_idx,
        ig_steps=xai_cfg["ig_steps"],
        max_remove=10,
        num_reorder=5,
        spatial_ratios=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        combined_frame_steps=[0, 1, 2, 3, 4, 5],
        combined_spatial_ratios=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        n_random_runs=20,
    )

    save_xai_evaluation(
        eval_result,
        os.path.join(base_dir, f"{video_id}_xai_evaluation.json"),
    )


if __name__ == "__main__":
    main()