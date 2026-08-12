import os
import torch

from src.XAI.integrated_gradients.integrated_gradients import (
    frame_importance_from_attributions,
)
from src.XAI.overlay import save_all_gradcam_overlays_with_scores
from src.XAI.make_video import make_video_from_frames


def select_topk_frames(
    frame_scores: torch.Tensor,
    mask: torch.Tensor | None = None,
    k: int = 175,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    frame_scores: [B, T]
    mask:         [B, T] or None

    returns:
        topk_indices: [B, k]
        topk_scores:  [B, k]
    """
    if frame_scores.ndim != 2:
        raise ValueError(
            f"Expected frame_scores with shape [B, T], got {tuple(frame_scores.shape)}"
        )

    scores = frame_scores.clone()

    if mask is not None:
        if mask.ndim != 2 or mask.shape != scores.shape:
            raise ValueError(
                f"Expected mask with shape [B, T], got {tuple(mask.shape)}"
            )
        scores = scores.masked_fill(~mask, float("-inf"))

    k = min(k, scores.shape[1])
    topk_scores, topk_indices = torch.topk(scores, k=k, dim=1)
    return topk_indices, topk_scores


def _resolve_target_class(target, pred):
    if target is None:
        return int(pred[0].item())

    if torch.is_tensor(target):
        if target.ndim == 0:
            return int(target.item())
        return int(target[0].item())

    return int(target)


def explain_video_with_ig_and_gradcam(
    ig_extractor,
    gradcam_extractor,
    seq_input,
    video_input,
    target=None,
    mask=None,
    ig_steps=50,
    topk=175,
    out_dir=None,
    save_prefix="sample",
    selected_paths=None,
    fps=25,
):
    """
    Obtain the prediction used as the Grad-CAM target class
    - IG on full sequence
    - Grad-CAM on full video
    - save/show all and top-k selected frames
    """
    if seq_input.ndim != 3 or seq_input.shape[0] != 1:
        raise ValueError(
            f"Expected seq_input [1, T, D], got {tuple(seq_input.shape)}"
        )

    if video_input.ndim != 5 or video_input.shape[0] != 1:
        raise ValueError(
            f"Expected video_input [1, T, C, H, W], got {tuple(video_input.shape)}"
        )

    # run a forward pass to obtain the model prediction before explanation, no Grad-CAM or IG yet
    logits = gradcam_extractor.forward_logits(
        video=video_input,
        mask=mask,
    )

    # binary case: one logit
    if logits.shape[1] == 1:
        pred = (torch.sigmoid(logits) > 0.5).long().squeeze(1)
    else:
        pred = logits.argmax(dim=1)

    target_class = _resolve_target_class(
        target=target,
        pred=pred,
    )

    # Integrated Gradients on full sequence input
    attributions, delta = ig_extractor.attribute(
        inputs=seq_input,
        baselines=torch.zeros_like(seq_input),
        target=target_class,
        mask=mask,
        n_steps=ig_steps,
    )

    frame_scores = frame_importance_from_attributions(
        attributions=attributions,
        mask=mask,
    )

    topk_indices, topk_scores = select_topk_frames(
        frame_scores=frame_scores,
        mask=mask,
        k=topk,
    )

    # Grad-CAM on full video, based on full video decision
    gradcam_result = gradcam_extractor(
        video=video_input,
        target_class=target_class,
        mask=mask,
    )

    if selected_paths is None:
        selected_paths = [""] * video_input.shape[1]

    if out_dir is not None:
        save_all_gradcam_overlays_with_scores(
            video_tensor=video_input[0],
            cam_tensor=gradcam_result["cam"][0],
            frame_scores=frame_scores[0],
            topk_indices=topk_indices[0],
            topk_scores=topk_scores[0],
            selected_paths=selected_paths,
            out_dir=out_dir,
            prefix=save_prefix,
            alpha=0.60,
            fps=fps,
        )

        video_out_path = os.path.join(
            os.path.dirname(out_dir),
            f"{save_prefix}_result.mp4",
        )

        make_video_from_frames(
            image_dir=out_dir,
            out_path=video_out_path,
            fps=fps,
        )

    return {
        "target_class": target_class,
        "logits": logits,
        "pred": pred,
        "attributions": attributions,
        "delta": delta,
        "frame_scores": frame_scores,
        "topk_indices": topk_indices,
        "topk_scores": topk_scores,
        "gradcam_result": gradcam_result,
    }