"""
Core orchestration for perturbation-based XAI faithfulness evaluation.

This module coordinates the faithfulness evaluation for both explanation
methods used in the project:

1. Integrated Gradients (temporal faithfulness)
   IG is computed on the Transformer input embeddings using a zero baseline.
   Positive frame-level IG scores are used to rank temporal positions.
   Highly relevant embedding positions are then progressively replaced with
   zero embeddings and compared with randomly selected valid positions.

2. Grad-CAM (spatial faithfulness)
   Grad-CAM maps are computed for the video frames. Frames are ranked by their
   mean Grad-CAM activation, and highly relevant pixels within the selected
   frames are masked. Their effect on the prediction is compared with random
   pixel masks of the same size.

If no explicit target class is provided, the model's predicted class is used
as the explanation target.

This module computes the explanations and selects the relevant temporal and
spatial evidence. The actual perturbation operations and random-baseline
comparisons are implemented in perturbation_eval.py.

The sequence mask excludes padded positions from the faithfulness
evaluation.
"""

import json
import os

import torch

from src.XAI.integrated_gradients.integrated_gradients import (
    IntegratedGradients,
    frame_importance_from_attributions,
)
from src.XAI.grad_CAM.grad_CAM import VAEGradCAM
from src.XAI.evaluation.Faithfulness.perturbation_eval import (
    XAIFaithfulnessEvaluator,
    gradcam_mean_per_frame,
    rank_positions,
)


def _to_serializable(obj):
    """Convert tensors and nested containers into JSON-serializable values."""
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, dict):
        return {key: _to_serializable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(value) for value in obj]
    if isinstance(obj, tuple):
        return [_to_serializable(value) for value in obj]
    return obj


def xai_faithfulness_evaluation(
    model,
    video_input: torch.Tensor,
    seq_input: torch.Tensor,
    mask: torch.Tensor | None = None,
    target_class: int | None = None,
    ig_steps: int = 50,
    max_remove: int = 25,
    gradcam_topk_frames: int = 25,
    spatial_top_ratio: float = 0.2,
    n_random_runs: int = 20,
    fill_value: float = 0.0,
) -> dict:
    """
    Evaluate temporal IG and spatial Grad-CAM faithfulness independently.

    Temporal IG evaluation:
        The highest-ranked Transformer-input embedding positions are replaced
        cumulatively with zero embeddings and compared with random positions.

    Spatial Grad-CAM evaluation:
        Frames are selected according to their own mean Grad-CAM activation.
        Within these frames, the highest-ranked Grad-CAM pixels are masked and
        compared with equally sized random pixel masks.
    """
    if video_input.ndim != 5 or video_input.shape[0] != 1:
        raise ValueError(
            f"Expected video_input [1, T, C, H, W], got {tuple(video_input.shape)}"
        )

    if seq_input.ndim != 3 or seq_input.shape[0] != 1:
        raise ValueError(
            f"Expected seq_input [1, T, D], got {tuple(seq_input.shape)}"
        )

    if video_input.shape[1] != seq_input.shape[1]:
        raise ValueError(
            "Video and embedding sequence lengths differ: "
            f"{video_input.shape[1]} vs {seq_input.shape[1]}"
        )

    if mask is not None and mask.shape != video_input.shape[:2]:
        raise ValueError(
            f"Expected mask {tuple(video_input.shape[:2])}, got {tuple(mask.shape)}"
        )

    if max_remove < 1:
        raise ValueError(f"max_remove must be at least 1, got {max_remove}")

    if gradcam_topk_frames < 1:
        raise ValueError(
            "gradcam_topk_frames must be at least 1, "
            f"got {gradcam_topk_frames}"
        )

    if n_random_runs < 1:
        raise ValueError(
            f"n_random_runs must be at least 1, got {n_random_runs}"
        )

    model.eval()

    # Obtain the original model prediction. It is used as explanation target
    # when no explicit target_class is provided.
    with torch.no_grad():
        logits = model(video_input, mask=mask)

        if logits.ndim != 2 or logits.shape[1] != 1:
            raise ValueError(
                "Expected one-logit BCE model with logits [B, 1], "
                f"got {tuple(logits.shape)}"
            )

        predicted_class = int(
            (torch.sigmoid(logits[0, 0]) > 0.5).long().item()
        )

    if target_class is None:
        target_class = predicted_class

    if target_class not in (0, 1):
        raise ValueError(
            f"target_class must be 0 or 1, got {target_class}"
        )

    print("[XAI] Computing Integrated Gradients...")

    # IG is computed on the Transformer input embeddings using a zero baseline.
    ig = IntegratedGradients(model.transformer_model)
    attributions, completeness_delta = ig.attribute(
        inputs=seq_input,
        baselines=torch.zeros_like(seq_input),
        target=target_class,
        mask=mask,
        n_steps=ig_steps,
    )

    ig_frame_scores = frame_importance_from_attributions(
        attributions=attributions,
        mask=mask,
    )[0]

    valid_mask = (
        mask[0].bool()
        if mask is not None
        else torch.ones_like(
            ig_frame_scores,
            dtype=torch.bool,
        )
    )

    n_valid = int(valid_mask.sum().item())
    required_positive = min(
        int(max_remove),
        n_valid,
    )
    n_positive = int(
        (
            (ig_frame_scores > 0.0)
            & valid_mask
        ).sum().item()
    )

    # Temporal perturbation removes positively supporting IG positions
    # Therefore enough positive positions must exist for the requested removal range
    if n_positive < required_positive:
        raise RuntimeError(
            "Positive IG support is insufficient for "
            "Faithfulness perturbation. "
            f"Available positive frames={n_positive}, "
            f"required={required_positive}, "
            f"max_remove={max_remove}."
        )

    print("[XAI] Computing Grad-CAM...")

    gradcam = VAEGradCAM(model)
    gradcam_result = gradcam(
        video=video_input,
        target_class=target_class,
        mask=mask,
    )
    cam = gradcam_result["cam"][0]

    # Mean Grad-CAM activation per frame is used only to select the frames
    # for the subsequent spatial occlusion evaluation.
    gradcam_frame_scores = gradcam_mean_per_frame(
        cam=cam,
        mask=mask,
    )

    gradcam_frame_indices = rank_positions(
        position_scores=gradcam_frame_scores,
        sequence_length=video_input.shape[1],
        mask=mask,
        k=gradcam_topk_frames,
    )

    print("[XAI] Running temporal embedding perturbation...")

    evaluator = XAIFaithfulnessEvaluator(model)

    temporal = evaluator.temporal_embedding_perturbation_vs_random(
        sequence=seq_input,
        mask=mask,
        target_class=target_class,
        temporal_importance=ig_frame_scores,
        max_remove=max_remove,
        n_random_runs=n_random_runs,
    )

    print("[XAI] Running spatial Grad-CAM occlusion...")

    # Within the selected frames, high-relevance Grad-CAM pixels are masked
    # and compared with random masks of the same size.
    spatial = evaluator.spatial_occlusion_vs_random(
        video=video_input,
        mask=mask,
        target_class=target_class,
        cam=cam,
        frame_indices=gradcam_frame_indices,
        top_ratio=spatial_top_ratio,
        n_random_runs=n_random_runs,
        fill_value=fill_value,
        frame_selection_method="top_gradcam_mean_activation",
    )

    return {
        "target_class": int(target_class),
        "predicted_class": predicted_class,
        "logit": float(logits[0, 0].detach().cpu()),
        "prob_ekel": float(
            torch.sigmoid(logits[0, 0]).detach().cpu()
        ),
        "ig_completeness_delta": _to_serializable(
            completeness_delta
        ),
        "ig_frame_scores": _to_serializable(
            ig_frame_scores
        ),
        "gradcam_frame_scores_mean": _to_serializable(
            gradcam_frame_scores
        ),
        "temporal_embedding_perturbation": temporal,
        "spatial_occlusion": spatial,
    }


def save_xai_evaluation(
    results: dict,
    out_dir: str,
    filename: str = "xai_faithfulness_eval.json",
) -> str:
    """Save the faithfulness evaluation results as JSON."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, filename)

    with open(out_path, "w", encoding="utf-8") as file:
        json.dump(
            _to_serializable(results),
            file,
            indent=2,
            ensure_ascii=False,
        )

    return out_path