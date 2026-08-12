
import torch
import torch.nn as nn
from typing import Optional, Tuple


class IntegratedGradients:
    """
    Integrated Gradients for sequential input of shape [Batchsize, Number of Frames, embedding-Dimension],
    Intended for temporal transformer input, mu/fc sequences,
    computes feature importance by using a path from a neutral baseline to the actual input
    """

    def __init__(self, model: nn.Module, multiply_by_inputs: bool = True):
        self.model = model
        self.multiply_by_inputs = multiply_by_inputs # attributions = avg_grads * (inputs - baselines)

    # calculate attribution
    def attribute(
        self,
        inputs: torch.Tensor,                      # [B, N, D], in this case embeddings
        baselines: Optional[torch.Tensor] = None, # [B, N, D]
        target: int = 0,                          # class
        mask: Optional[torch.Tensor] = None,      # [B, N]; for padding
        n_steps: int = 50,                        # on the path
    ) -> Tuple[torch.Tensor, torch.Tensor]:       # returns  (Tensor, Tensor)
        if inputs.ndim != 3:
            raise ValueError(f"Expected inputs with shape [B, N, D], got {tuple(inputs.shape)}")

        # set baseline to 0-embeddings
        baselines = torch.zeros_like(inputs) if baselines is None else baselines

        if baselines.shape != inputs.shape:
            raise ValueError(
                f"Baselines must match inputs shape, got {tuple(baselines.shape)} vs {tuple(inputs.shape)}"
            )

        B, N, D = inputs.shape
        device = inputs.device

        # Set padded positions to baseline so their attribution becomes zero
        if mask is not None:
            if mask.ndim != 2 or mask.shape != (B, N):
                raise ValueError(f"Expected mask with shape [B, N], got {tuple(mask.shape)}")
            inputs = torch.where(mask.unsqueeze(-1), inputs, baselines)

        delta = inputs - baselines  # difference

        # linspace creates evenly distributed values between 0 and 1
        # view converts alphas into form [n_steps, 1, 1, 1]
        # [n_steps, 1, 1, 1] * [B, N, D] -> [n_steps, B, N, D]
        alphas = torch.linspace(0.0, 1.0, n_steps, device=device).view(n_steps, 1, 1, 1)
        # x_α​=x′+α(x−x′)
        # x′ = Baseline
        # x = true Input
        # α = value between 0 and 1
        # unsqueeze: baseline & delta to [1, B, N, D]
        scaled_inputs = baselines.unsqueeze(0) + alphas * delta.unsqueeze(0)

        # [n_steps, B, N, D] -> [n_steps*B, N, D]
        # one batch instead of n_steps
        scaled_inputs = scaled_inputs.reshape(n_steps * B, N, D).requires_grad_(True)

        # [B, N] to [1, B, N] tp [n_steps, B, N] to [n_steps*B, N]
        expanded_mask = None
        if mask is not None:
            expanded_mask = mask.unsqueeze(0).expand(n_steps, B, N).reshape(n_steps * B, N)

        # forward pass through model
        outputs = self._forward(scaled_inputs, expanded_mask)
        # select one goal class (0 or 1)
        chosen = self._select_targets(outputs, target)

        # calculate gradients
        grads = torch.autograd.grad(
            outputs=chosen.sum(),   # logits for class
            inputs=scaled_inputs,   # scaled_inputs.shape = [n_steps * B, N, D]
            create_graph=False,
            retain_graph=False,
        )[0]

        # [n_steps * B, N, D] to [n_steps, B, N, D]
        # compute average on whole path from baseline to input
        avg_grads = grads.reshape(n_steps, B, N, D).mean(dim=0)

        attributions = avg_grads * delta if self.multiply_by_inputs else avg_grads

        # reconvert padding to 0
        if mask is not None:
            attributions = attributions * mask.unsqueeze(-1).to(attributions.dtype)

        # convergence_delta check
        out_in = self._select_targets(self._forward(inputs, mask), target)
        out_base = self._select_targets(self._forward(baselines, mask), target)
        approx_diff = attributions.reshape(B, -1).sum(dim=1)
        delta_conv = (out_in - out_base) - approx_diff
        return attributions, delta_conv

    # wrapper for model
    def _forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.model(x, mask=mask)
        out = out[0] if isinstance(out, tuple) else out

        if not torch.is_tensor(out):
            raise TypeError("Model forward must return a tensor or a tuple whose first element is a tensor.")

        return out

    # select logits for needed class from logits
    # out = [B, 2]      [n# videos in batch, n# classes]
    # e.g.
    # out =
    # [[ 2.1, -1.3],
    # [ 0.5,  1.2]]
    # select logits for needed class from logits
    # multiclass:
    # out = [B, C]
    #
    # binary BCE case:
    # out = [B, 1]
    # target = 1 -> positive class evidence
    # target = 0 -> negative class evidence
    def _select_targets(
        self,
        out: torch.Tensor,
        target: int,
    ) -> torch.Tensor:
        if out.ndim != 2:
            raise ValueError(f"Expected model outputs [B, C], got {tuple(out.shape)}")

        # BCE / single-logit case
        if out.shape[1] == 1:
            if target not in (0, 1):
                raise ValueError(f"Binary target must be 0 or 1, got {target}")

            # class 1 = positive evidence
            if target == 1:
                return out[:, 0]

            # class 0 = negative evidence
            return -out[:, 0]

        # multiclass case
        if target < 0 or target >= out.shape[1]:
            raise ValueError(f"target must be between 0 and {out.shape[1] - 1}, got {target}")

        return out[:, target]
        
# feature-attributions -> frame-importance scores
# Returns frame_scores of shape [B, N]
def frame_importance_from_attributions(
    attributions: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Convert feature-level IG attributions to normalized positive
    frame-level relevance scores.
    """
    if attributions.ndim != 3:
        raise ValueError(
            "Expected attributions with shape [B, N, D], "
            f"got {tuple(attributions.shape)}"
        )

    # Sum signed feature attributions to obtain one net
    # contribution per frame.
    scores = attributions.sum(dim=-1)

    if mask is not None:
        if mask.ndim != 2 or mask.shape != scores.shape:
            raise ValueError(
                f"Expected mask with shape [B, N], "
                f"got {tuple(mask.shape)}"
            )

        scores = scores * mask.to(scores.dtype)

    if not torch.isfinite(scores).all():
        raise RuntimeError(
            "IG frame contributions contain NaN or Inf."
        )

    # Retain only positive support for the explained class.
    scores = scores.clamp_min(0.0)

    positive_sums = scores.sum(
        dim=1,
        keepdim=True,
    )

    zero_support_rows = torch.where(
        positive_sums.squeeze(1) <= 0.0
    )[0]

    if zero_support_rows.numel() > 0:
        indices = (
            zero_support_rows
            .detach()
            .cpu()
            .tolist()
        )

        raise RuntimeError(
            "No positive IG support is available for "
            f"batch item(s) {indices}."
        )

    scores = scores / positive_sums

    if not torch.isfinite(scores).all():
        raise RuntimeError(
            "Normalized positive IG support contains "
            "NaN or Inf."
        )

    normalized_sums = scores.sum(dim=1)

    if not torch.allclose(
        normalized_sums,
        torch.ones_like(normalized_sums),
        atol=1e-6,
        rtol=1e-6,
    ):
        raise RuntimeError(
            "Normalized positive IG support does not "
            "sum to 1."
        )

    return scores
