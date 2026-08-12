"""
Perturbation-based faithfulness evaluation for temporal IG and spatial Grad-CAM.

Temporal faithfulness:
- Selected frame embeddings are progressively replaced with zero embeddings.
- IG-ranked positions are compared with randomly selected valid positions.

Spatial faithfulness:
- Highly relevant Grad-CAM pixels are occluded within selected frames.
- Grad-CAM-selected regions are compared with random regions of the same size.

The sequence mask excludes padded positions from the perturbation
evaluation.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from src.XAI.evaluation.xai_common import progress


def check_bce_logits(logits: torch.Tensor) -> None:
    if logits.ndim != 2 or logits.shape[1] != 1:
        raise ValueError(
            f"Expected BCE logits [B, 1], got {tuple(logits.shape)}. "
            "This evaluator supports only one-logit BCE models."
        )


def target_score_prob_pred(
    logits: torch.Tensor,
    target_class: int,
) -> tuple[float, float, int]:
    """
    Return the target-class score, target-class probability, and prediction.

    For class 0, the logit sign is reversed so that a higher score consistently
    represents stronger evidence for the explained target class.
    """
    check_bce_logits(logits)
    if target_class not in (0, 1):
        raise ValueError(f"target_class must be 0 or 1, got {target_class}")

    logit = logits[:, 0]
    prob_disgust = torch.sigmoid(logit)
    pred = (prob_disgust > 0.5).long()

    score = logit if target_class == 1 else -logit
    prob = prob_disgust if target_class == 1 else 1.0 - prob_disgust
    return float(score.item()), float(prob.item()), int(pred.item())


def compute_auc(probs: list[float]) -> float:
    """
    Compute the area under the perturbation probability curve.

    Probabilities are normalized by the unperturbed probability at step 0.
    A lower curve therefore indicates a stronger or earlier probability
    decrease during progressive perturbation.
    """
    if len(probs) < 2:
        return 0.0

    y = np.asarray(probs, dtype=np.float32)

    # Express the perturbation curve relative to the original prediction.
    y = y / (y[0] + 1e-8)

    # Map all perturbation curves to the same interval [0, 1].
    x = np.linspace(0.0, 1.0, len(y), dtype=np.float32)
    return float(np.trapz(y, x))


@dataclass
class CurveResult:
    """Store one progressive perturbation curve and its summary metrics."""

    steps: list[int | float]
    scores: list[float]
    probs: list[float]
    preds: list[int]
    auc: float = field(init=False)
    score_drop_total: float = field(init=False)
    prob_drop_total: float = field(init=False)
    first_flip_step: int | float | None = field(init=False)

    def __post_init__(self) -> None:
        self.auc = compute_auc(self.probs)

        # Total change between the unperturbed input and the final step.
        self.score_drop_total = (
            self.scores[0] - self.scores[-1] if self.scores else 0.0
        )
        self.prob_drop_total = (
            self.probs[0] - self.probs[-1] if self.probs else 0.0
        )

        # Record the first perturbation step that changes the prediction.
        base_pred = self.preds[0] if self.preds else None
        self.first_flip_step = next(
            (
                step
                for step, pred in zip(self.steps, self.preds)
                if pred != base_pred
            ),
            None,
        )

    def to_dict(self) -> dict:
        return {
            "steps": self.steps,
            "scores": self.scores,
            "probs": self.probs,
            "preds": self.preds,
            "auc": self.auc,
            "score_drop_total": self.score_drop_total,
            "prob_drop_total": self.prob_drop_total,
            "first_flip_step": self.first_flip_step,
        }


def summarize_curves(curves: list[CurveResult]) -> dict:
    """Summarize repeated random perturbation curves."""
    if not curves:
        raise ValueError("At least one curve is required for summarization.")

    def mean_std(values: list[float]) -> tuple[float, float]:
        return float(np.mean(values)), float(np.std(values))

    auc_mean, auc_std = mean_std([curve.auc for curve in curves])
    score_mean, score_std = mean_std(
        [curve.score_drop_total for curve in curves]
    )
    prob_mean, prob_std = mean_std(
        [curve.prob_drop_total for curve in curves]
    )
    flips = [
        curve.first_flip_step
        for curve in curves
        if curve.first_flip_step is not None
    ]

    return {
        "auc_mean": auc_mean,
        "auc_std": auc_std,
        "score_drop_total_mean": score_mean,
        "score_drop_total_std": score_std,
        "prob_drop_total_mean": prob_mean,
        "prob_drop_total_std": prob_std,
        "first_flip_step_mean": float(np.mean(flips)) if flips else None,
        "first_flip_step_std": float(np.std(flips)) if flips else None,
    }


def get_valid_positions(
    sequence_length: int,
    mask: torch.Tensor | None,
) -> list[int]:
    """
    Return sequence positions marked as valid by the model mask.

    The mask excludes padding only. Repeated occurrences of the same source
    frame are still separate valid sequence positions at this level.
    """
    if sequence_length <= 0:
        raise ValueError(
            f"sequence_length must be positive, got {sequence_length}"
        )

    if mask is None:
        return list(range(sequence_length))

    if mask.shape != (1, sequence_length):
        raise ValueError(
            f"Expected mask [1, {sequence_length}], got {tuple(mask.shape)}"
        )

    valid = torch.where(mask[0].bool())[0].detach().cpu().tolist()
    if not valid:
        raise ValueError("No valid sequence positions in mask.")
    return valid


def rank_positions(
    position_scores: torch.Tensor,
    sequence_length: int,
    mask: torch.Tensor | None,
    k: int,
) -> list[int]:
    """Return the highest-scoring valid sequence positions."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    scores = position_scores.detach()
    if scores.ndim == 2:
        if scores.shape[0] != 1:
            raise ValueError(
                "Expected position scores [T] or [1, T], "
                f"got {tuple(scores.shape)}"
            )
        scores = scores[0]
    scores = scores.flatten()

    if scores.numel() != sequence_length:
        raise ValueError(
            f"Expected {sequence_length} position scores, "
            f"got {scores.numel()}"
        )

    valid = get_valid_positions(sequence_length, mask)
    valid_tensor = torch.tensor(
        valid,
        device=scores.device,
        dtype=torch.long,
    )

    # Only valid, non-padding positions can enter the ranking.
    ranked = valid_tensor[
        torch.argsort(scores[valid_tensor], descending=True)
    ]
    return ranked[: min(k, len(valid))].detach().cpu().tolist()


def sample_positions(
    sequence_length: int,
    mask: torch.Tensor | None,
    k: int,
    device: torch.device,
) -> list[int]:
    """Select valid sequence positions for the random faithfulness baseline."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")

    valid = get_valid_positions(sequence_length, mask)
    n_select = min(k, len(valid))
    if n_select == 0:
        return []

    valid_tensor = torch.tensor(valid, device=device, dtype=torch.long)
    permutation = torch.randperm(len(valid), device=device)
    return (
        valid_tensor[permutation[:n_select]]
        .detach()
        .cpu()
        .tolist()
    )


def replace_embeddings_with_zero(
    sequence: torch.Tensor,
    position_indices: list[int],
) -> torch.Tensor:
    """
    Replace selected frame embeddings with the zero-embedding baseline.

    The temporal faithfulness analysis therefore perturbs Transformer
    embeddings rather than removing or modifying the original image frames.
    """
    if sequence.ndim != 3 or sequence.shape[0] != 1:
        raise ValueError(
            f"Expected embedding sequence [1, T, D], got {tuple(sequence.shape)}"
        )

    perturbed = sequence.clone()
    if not position_indices:
        return perturbed

    indices = torch.tensor(
        position_indices,
        device=sequence.device,
        dtype=torch.long,
    )
    perturbed[:, indices, :] = 0.0
    return perturbed



def gradcam_mean_per_frame(
    cam: torch.Tensor,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """
    Reduce each Grad-CAM heatmap to one temporal relevance score.

    All heatmaps have identical spatial dimensions, so mean and sum yield
    the same temporal ranking. Mean activation is used for interpretability.
    """
    if cam.ndim == 4:
        if cam.shape[0] != 1:
            raise ValueError(
                "Expected CAM [T, H, W] or [1, T, H, W], "
                f"got {tuple(cam.shape)}"
            )
        cam = cam[0]

    if cam.ndim != 3:
        raise ValueError(
            "Expected CAM [T, H, W] or [1, T, H, W], "
            f"got {tuple(cam.shape)}"
        )

    frame_scores = cam.mean(dim=(-2, -1))

    if mask is not None:
        if mask.shape != (1, cam.shape[0]):
            raise ValueError(
                f"Expected mask [1, {cam.shape[0]}], "
                f"got {tuple(mask.shape)}"
            )

        # Padded positions must not be selected as relevant frames.
        frame_scores = frame_scores.masked_fill(
            ~mask[0].bool(),
            float("-inf"),
        )

    return frame_scores


def resize_cam_to_video(
    cam: torch.Tensor,
    video: torch.Tensor,
) -> torch.Tensor:
    """Resize Grad-CAM maps to the spatial resolution of the input frames."""
    if cam.ndim == 4:
        if cam.shape[0] != 1:
            raise ValueError(
                f"Expected CAM [T, H, W] or [1, T, H, W], got {tuple(cam.shape)}"
            )
        cam = cam[0]

    if cam.ndim != 3:
        raise ValueError(
            f"Expected CAM [T, H, W] or [1, T, H, W], got {tuple(cam.shape)}"
        )
    if cam.shape[0] != video.shape[1]:
        raise ValueError(
            f"CAM T={cam.shape[0]} does not match video T={video.shape[1]}"
        )

    height, width = video.shape[-2:]
    if cam.shape[-2:] == (height, width):
        return cam

    return F.interpolate(
        cam.unsqueeze(1),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def build_region_masks(
    cam: torch.Tensor,
    ratio: float,
    random_regions: bool,
) -> torch.Tensor:
    """
    Build one binary spatial mask per frame.

    For the Grad-CAM condition, the pixels with the highest relevance are
    selected. For the random baseline, the same number of pixels is selected
    randomly so that only the spatial location differs between conditions.
    """
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")

    masks = []
    for cam_2d in cam:
        flat = cam_2d.flatten()
        n_masked = (
            max(1, int(round(ratio * flat.numel())))
            if ratio > 0.0
            else 0
        )
        mask = torch.zeros_like(flat, dtype=torch.bool)

        if n_masked > 0:
            if random_regions:
                indices = torch.randperm(
                    flat.numel(),
                    device=cam_2d.device,
                )[:n_masked]
            else:
                indices = torch.topk(flat, k=n_masked).indices
            mask[indices] = True

        masks.append(mask.view_as(cam_2d))

    return torch.stack(masks, dim=0)


def apply_region_masks(
    video: torch.Tensor,
    region_masks: torch.Tensor,
    frame_indices: list[int],
    fill_value: float = 0.0,
) -> torch.Tensor:
    """Occlude the selected pixels in the requested video frames."""
    perturbed = video.clone()
    if not frame_indices:
        return perturbed

    indices = torch.tensor(
        frame_indices,
        device=video.device,
        dtype=torch.long,
    )
    masks = region_masks[indices].unsqueeze(1).to(perturbed.dtype)

    # Only the selected spatial pixels are replaced; the frames remain
    # at their original positions in the input sequence.
    perturbed[:, indices] = (
        perturbed[:, indices] * (1.0 - masks) + fill_value * masks
    )
    return perturbed


class XAIFaithfulnessEvaluator:
    """
    Perturbation-based faithfulness evaluation for IG and Grad-CAM.

    IG is evaluated temporally by replacing relevant frame embeddings.
    Grad-CAM is evaluated spatially by occluding relevant image regions.
    Both are compared with corresponding random baselines.
    """

    def __init__(self, model: torch.nn.Module):
        self.model = model.eval()

    @torch.no_grad()
    def predict_video(
        self,
        video: torch.Tensor,
        mask: torch.Tensor | None,
        target_class: int,
    ) -> tuple[float, float, int]:
        """Evaluate the complete model on an image sequence."""
        logits = self.model(video, mask=mask)
        return target_score_prob_pred(logits, target_class)

    @torch.no_grad()
    def predict_embeddings(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor | None,
        target_class: int,
    ) -> tuple[float, float, int]:
        """Evaluate the temporal model on an already encoded frame sequence."""
        logits = self.model.transformer_model(sequence, mask=mask)
        return target_score_prob_pred(logits, target_class)

    @torch.no_grad()
    def temporal_embedding_curve(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor | None,
        target_class: int,
        position_order: list[int],
    ) -> CurveResult:
        """
        Progressively replace embeddings and record the model response.

        Step 0 is the unperturbed sequence. Each subsequent step additionally
        replaces one position from position_order with the zero embedding.
        """
        scores: list[float] = []
        probs: list[float] = []
        preds: list[int] = []

        for step in progress(
            range(len(position_order) + 1),
            desc="Temporal embedding perturbation curve",
            unit="step",
            leave=False,
        ):
            perturbed_sequence = replace_embeddings_with_zero(
                sequence,
                position_order[:step],
            )
            score, prob, pred = self.predict_embeddings(
                perturbed_sequence,
                mask,
                target_class,
            )
            scores.append(score)
            probs.append(prob)
            preds.append(pred)

        return CurveResult(
            steps=list(range(len(position_order) + 1)),
            scores=scores,
            probs=probs,
            preds=preds,
        )

    def temporal_embedding_perturbation_vs_random(
        self,
        sequence: torch.Tensor,
        mask: torch.Tensor | None,
        target_class: int,
        temporal_importance: torch.Tensor,
        max_remove: int,
        n_random_runs: int = 20,
    ) -> dict:
        """
        Compare perturbation of the highest-ranked IG positions with random
        perturbation of the same number of valid sequence positions.
        """
        if sequence.ndim != 3 or sequence.shape[0] != 1:
            raise ValueError(
                f"Expected embedding sequence [1, T, D], got {tuple(sequence.shape)}"
            )
        if n_random_runs <= 0:
            raise ValueError(
                f"n_random_runs must be positive, got {n_random_runs}"
            )

        sequence_length = sequence.shape[1]

        # Rank valid positions by the supplied temporal relevance scores.
        ranked_positions = rank_positions(
            position_scores=temporal_importance,
            sequence_length=sequence_length,
            mask=mask,
            k=max_remove,
        )

        # Perturb the most relevant IG positions first.
        top_curve = self.temporal_embedding_curve(
            sequence=sequence,
            mask=mask,
            target_class=target_class,
            position_order=ranked_positions,
        )

        # Repeat the same embedding-replacement procedure at random positions.
        random_curves: list[CurveResult] = []
        for _ in progress(
            range(n_random_runs),
            desc="Temporal random embedding baselines",
            unit="run",
            leave=False,
        ):
            random_order = sample_positions(
                sequence_length=sequence_length,
                mask=mask,
                k=max_remove,
                device=sequence.device,
            )
            random_curves.append(
                self.temporal_embedding_curve(
                    sequence=sequence,
                    mask=mask,
                    target_class=target_class,
                    position_order=random_order,
                )
            )

        return {
            "method": "temporal_embedding_perturbation_top_ig_vs_random",
            "perturbation": "replace_selected_embeddings_with_zero",
            "baseline": "zero_embedding",
            "max_remove": len(ranked_positions),
            "top_position_indices": ranked_positions,
            "top_ig_curve": top_curve.to_dict(),
            "random_summary": summarize_curves(random_curves),
        }

    @torch.no_grad()
    def spatial_occlusion_once(
        self,
        video: torch.Tensor,
        mask: torch.Tensor | None,
        target_class: int,
        cam: torch.Tensor,
        frame_indices: list[int],
        top_ratio: float,
        random_regions: bool,
        fill_value: float = 0.0,
    ) -> dict:
        """
        Apply one spatial occlusion and measure its effect on the prediction.

        Depending on random_regions, either the most relevant Grad-CAM pixels
        or an equally sized random set of pixels is occluded.
        """
        resized_cam = resize_cam_to_video(cam, video)
        region_masks = build_region_masks(
            resized_cam,
            top_ratio,
            random_regions=random_regions,
        )
        perturbed = apply_region_masks(
            video,
            region_masks,
            frame_indices,
            fill_value=fill_value,
        )

        score_orig, prob_orig, pred_orig = self.predict_video(
            video,
            mask,
            target_class,
        )
        score_new, prob_new, pred_new = self.predict_video(
            perturbed,
            mask,
            target_class,
        )

        # Positive drops mean that removing the selected spatial evidence
        # reduced support for the explained target class.
        return {
            "score_orig": score_orig,
            "score_perturbed": score_new,
            "score_drop": score_orig - score_new,
            "prob_orig": prob_orig,
            "prob_perturbed": prob_new,
            "prob_drop": prob_orig - prob_new,
            "pred_orig": pred_orig,
            "pred_perturbed": pred_new,
            "pred_changed": pred_orig != pred_new,
        }

    def spatial_occlusion_vs_random(
        self,
        video: torch.Tensor,
        mask: torch.Tensor | None,
        target_class: int,
        cam: torch.Tensor,
        frame_indices: list[int],
        top_ratio: float = 0.2,
        n_random_runs: int = 20,
        fill_value: float = 0.0,
        frame_selection_method: str = "provided_frame_indices",
    ) -> dict:
        """
        Compare Grad-CAM-based spatial occlusion with random occlusion.

        Both conditions operate on the same valid frames and mask the same
        proportion of pixels. Only the spatial locations of the masked pixels
        differ between the Grad-CAM and random conditions.
        """
        if n_random_runs <= 0:
            raise ValueError(
                f"n_random_runs must be positive, got {n_random_runs}"
            )

        # Exclude padded sequence positions from spatial perturbation.
        valid = set(
            get_valid_positions(
                sequence_length=video.shape[1],
                mask=mask,
            )
        )
        valid_frame_indices = [
            index for index in frame_indices if index in valid
        ]
        if not valid_frame_indices:
            raise ValueError("No valid frame_indices for spatial occlusion.")

        # Occlude the pixels with the highest Grad-CAM relevance.
        top = self.spatial_occlusion_once(
            video=video,
            mask=mask,
            target_class=target_class,
            cam=cam,
            frame_indices=valid_frame_indices,
            top_ratio=top_ratio,
            random_regions=False,
            fill_value=fill_value,
        )

        # Random regions use the same number of pixels and are repeated to
        # provide a stable comparison baseline.
        random_runs = []
        for _ in progress(
            range(n_random_runs),
            desc="Spatial random occlusion baselines",
            unit="run",
            leave=False,
        ):
            random_runs.append(
                self.spatial_occlusion_once(
                    video=video,
                    mask=mask,
                    target_class=target_class,
                    cam=cam,
                    frame_indices=valid_frame_indices,
                    top_ratio=top_ratio,
                    random_regions=True,
                    fill_value=fill_value,
                )
            )

        return {
            "method": "spatial_occlusion_top_gradcam_regions_vs_random_regions",
            "perturbation": "mask_selected_pixels_with_zero",
            "fill_value_normalized": float(fill_value),
            "frame_selection_method": frame_selection_method,
            "frame_indices": valid_frame_indices,
            "top_ratio": top_ratio,
            "top_regions": top,
            "random_regions_summary": {
                "score_drop_mean": float(
                    np.mean([run["score_drop"] for run in random_runs])
                ),
                "score_drop_std": float(
                    np.std([run["score_drop"] for run in random_runs])
                ),
                "prob_drop_mean": float(
                    np.mean([run["prob_drop"] for run in random_runs])
                ),
                "prob_drop_std": float(
                    np.std([run["prob_drop"] for run in random_runs])
                ),
                "pred_changed_mean": float(
                    np.mean(
                        [int(run["pred_changed"]) for run in random_runs]
                    )
                ),
            },
        }  