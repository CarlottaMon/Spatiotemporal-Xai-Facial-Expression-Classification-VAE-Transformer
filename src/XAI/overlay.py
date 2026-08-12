from pathlib import Path
import re

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from src.XAI.evaluation.xai_common import progress




def denorm_frame(x: torch.Tensor) -> torch.Tensor:
    """
    x: [C, H, W] in [-1, 1] -> [C, H, W] in [0, 1]
    """
    return (x * 0.5 + 0.5).clamp(0, 1)


def upsample_cam(cam: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """
    cam: [Hc, Wc]
    returns: [H, W]
    """
    cam = cam.unsqueeze(0).unsqueeze(0)
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
    return cam[0, 0]

def overlay_heatmap(
    frame: torch.Tensor,
    cam: torch.Tensor,
    alpha: float = 0.50,
    threshold: float = 0.03,
) -> torch.Tensor:
    """
    Overlay a Grad-CAM heatmap on a denormalized RGB frame

    Important:
    Grad-CAMs attributions are normalized before visualization over the full video. 
    This preserves comparability between frames.

    """
    frame = frame.clamp(0, 1)

    cam = torch.nan_to_num(cam.float(), nan=0.0, posinf=0.0, neginf=0.0)
    cam = cam.clamp(0, 1)

    # Visual suppression only. Quantitative CAM values are not changed elsewhere.
    if threshold is not None and threshold > 0:
        cam_visible = cam.clone()
        cam_visible[cam_visible < threshold] = 0.0
    else:
        cam_visible = cam

    heatmap = jet_colormap(cam_visible)

    # Pixel-wise alpha: strong CAM -> stronger overlay; weak CAM -> mostly original frame.
    alpha_map = (alpha * cam_visible).unsqueeze(0)
    overlay = frame * (1.0 - alpha_map) + heatmap * alpha_map

    return overlay.clamp(0, 1)


def jet_colormap(x: torch.Tensor) -> torch.Tensor:
    """
    JET-like RGB colormap in torch

    x: [H, W] in [0, 1]
    returns: [3, H, W] in [0, 1]
    """
    x = x.clamp(0, 1)

    r = torch.clamp(1.5 - torch.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = torch.clamp(1.5 - torch.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = torch.clamp(1.5 - torch.abs(4.0 * x - 1.0), 0.0, 1.0)

    return torch.stack([r, g, b], dim=0)


def frame_time_from_path(frame_path: str, fps: int) -> tuple[int | None, float | None]:
    """
    Extract original frame number and timestamp from frame path

    Example:
    ..._frame_000038.jpg -> frame_number=38, time_sec=1.52 for fps=25
    """
    match = re.search(r"_frame_(\d+)\.jpg$", str(frame_path))
    if match is None:
        return None, None

    frame_number = int(match.group(1))
    time_sec = frame_number / float(fps)
    return frame_number, time_sec

def score_to_rgb(score: float) -> tuple[int, int, int]:
    """
    Map score in [0,1] from white to red.
    low  -> white
    high -> red
    """
    score = float(max(0.0, min(1.0, score)))

    r = 255
    g = int(255 * (1.0 - score))
    b = int(255 * (1.0 - score))
    return r, g, b


def tensor_to_pil(img: torch.Tensor) -> Image.Image:
    """
    img: [C, H, W] in [0,1]
    """
    arr = (
        img.detach().cpu().permute(1, 2, 0).numpy() * 255.0
    ).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_original_frame_for_visualization(
    frame_path: str,
    fallback_frame: torch.Tensor,
) -> torch.Tensor:
    
    """
    Load the original selected JPG as an RGB tensor in [0, 1].

    Grad-CAM is computed from the normalized and resized model input, whose
    values lie in [-1, 1]. For export, the original image is used to preserve
    its resolution. If the image cannot be loaded, the provided fallback frame
    is returned. The fallback is denormalized to [0, 1] by denorm_frame() in 
    save_all_gradcam_overlays_with_scores() before this function is called.
    """

    if frame_path:
        path = Path(frame_path)

        if path.is_file():
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    return torch.from_numpy(arr).permute(2, 0, 1)
            except Exception as exc:
                print(
                    f"[WARN] Could not load original visualization frame "
                    f"{frame_path}: {exc}"
                )

    return fallback_frame

def add_outside_border(
    frame: torch.Tensor,
    score: float,
    thickness: int = 8,
) -> torch.Tensor:
    """
    frame: [C, H, W] in [0,1]
    returns: [C, H+2*thickness, W+2*thickness]
    """
    base = tensor_to_pil(frame)
    w, h = base.size

    color = score_to_rgb(score)

    canvas = Image.new(
        "RGB",
        (w + 2 * thickness, h + 2 * thickness),
        color=color,
    )
    canvas.paste(base, (thickness, thickness))

    return pil_to_tensor(canvas)


def add_bottom_caption(
    frame: torch.Tensor,
    lines: list[str],
    font_size: int = 22,
    pad_x: int = 16,
    pad_y: int = 12,
    line_spacing: int = 5,
) -> torch.Tensor:
    
    """
    Add a white caption area below a visualization. 
    Add caption after enlarging the frame to keep the text sharp.
    """

    base = tensor_to_pil(frame)
    w, h = base.size

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
    except Exception:
        font = ImageFont.load_default()

    dummy = Image.new("RGB", (w, h), color=(255, 255, 255))
    dummy_draw = ImageDraw.Draw(dummy)

    line_heights = []
    for line in lines:
        bbox = dummy_draw.textbbox((0, 0), line, font=font)
        line_heights.append(max(font_size, bbox[3] - bbox[1]))

    text_height = sum(line_heights)
    text_height += line_spacing * max(0, len(lines) - 1)
    extra_height = 2 * pad_y + text_height

    canvas = Image.new(
        "RGB",
        (w, h + extra_height),
        color=(255, 255, 255),
    )
    canvas.paste(base, (0, 0))

    draw = ImageDraw.Draw(canvas)
    y = h + pad_y

    for line, line_height in zip(lines, line_heights):
        draw.text(
            (pad_x, y),
            line,
            fill=(0, 0, 0),
            font=font,
        )
        y += line_height + line_spacing

    return pil_to_tensor(canvas)


def save_all_gradcam_overlays_with_scores(
    video_tensor: torch.Tensor,      # [T, C, H, W] in [-1, 1]
    cam_tensor: torch.Tensor,        # [T, Hc, Wc] normalized on full video
    frame_scores: torch.Tensor,      # [T] in [0,1]
    topk_indices: torch.Tensor,      # [K]
    topk_scores: torch.Tensor,       # [K]
    selected_paths: list[str],
    out_dir,
    alpha: float,
    fps: int = 25,
    prefix: str = "sample",
    export_size: int = 768,
):
    
    """
    Save all frames with:
    - Grad-CAM overlay
    - IG score text
    - colored border based on IG score
    - TOP-k rank text for selected frames
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_frames = int(video_tensor.shape[0])

    topk_rank = {}
    for rank, (idx, score) in enumerate(
        zip(topk_indices.tolist(), topk_scores.tolist()),
        start=1,
    ):
        topk_rank[int(idx)] = (rank, float(score))

    for t in progress(
        range(video_tensor.shape[0]),
        desc=f"Saving Grad-CAM overlays: {prefix}",
        unit="frame",
        leave=False,
    ):
        fallback_frame = denorm_frame(
            video_tensor[t].detach().cpu()
        )

        frame_path = (
            selected_paths[t]
            if t < len(selected_paths)
            else ""
        )

        # Use the original selected JPG for the exported visualization.
        # The attribution itself remains based on the model input.
        frame = load_original_frame_for_visualization(
            frame_path=frame_path,
            fallback_frame=fallback_frame,
        )

        cam = cam_tensor[t].detach().cpu().clamp(0, 1)

        if export_size is not None and export_size > 0:
            frame = F.interpolate(
                frame.unsqueeze(0),
                size=(export_size, export_size),
                mode="bicubic",
                align_corners=False,
            ).squeeze(0)

        vis_h, vis_w = frame.shape[-2:]
        cam_up = upsample_cam(cam, size=(vis_h, vis_w)).clamp(0, 1)

        ig_score = float(frame_scores[t].item())

        overlay = overlay_heatmap(frame, cam_up, alpha=alpha)

        border_thickness = max(
            6,
            int(round(min(vis_h, vis_w) * 0.015)),
        )
        overlay = add_outside_border(
            overlay,
            score=ig_score,
            thickness=border_thickness,
        )

        orig_frame_number, time_sec = frame_time_from_path(
            frame_path,
            fps=fps,
        )

        lines = [
            f"Selected frame: {t + 1} / {n_frames}",
            f"Time: {time_sec:.2f} s" if time_sec is not None else "Time: NA",
            f"IG score: {ig_score:.4f}",
        ]

        if t in topk_rank:
            rank, _ = topk_rank[t]
            lines.append(f"IG rank: {rank} / {n_frames}")

        font_size = max(18, int(round(vis_w * 0.043)))

        overlay_tensor = add_bottom_caption(
            overlay,
            lines,
            font_size=font_size,
        )

        if t in topk_rank:
            rank, _ = topk_rank[t]
            filename = f"{prefix}_frame{t:03d}_top{rank}_ig{ig_score:.4f}_overlay.png"
        else:
            filename = f"{prefix}_frame{t:03d}_ig{ig_score:.4f}_overlay.png"

        save_image(overlay_tensor, out_dir / filename)
