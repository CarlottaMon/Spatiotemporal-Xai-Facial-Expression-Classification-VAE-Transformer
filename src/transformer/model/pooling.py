import torch
import torch.nn as nn

"""
Different versions of Pooling for experimenting

Attention pooling based on Anna Thalers master thesis
"""

class MeanPooling(nn.Module):
    """
    frame sequence [B, N, D] to video vector [B, D]
    """

    def forward(self, x, mask=None):

        if mask is None:
            return x.mean(dim=1)

        mask = mask.unsqueeze(-1).float()      # adds dimension to [B, N, 1]
        x = x * mask    # padded frames to 0

        denom = mask.sum(dim=1).clamp(min=1.0) # count true frames, Clamps all elements in input into the range [ min, max ], mitigates 0 division
        return x.sum(dim=1) / denom # sum of all frame vectors / number of frames


# Additive Attention
class AttentionPooling(nn.Module):
    """
    different weight per frame
    """
    def __init__(self, d_model):
        super().__init__()

        # calculate score per frame
        self.attn = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, x, mask=None, return_weights=False):

        # x: [B, N, D]

        scores = self.attn(x).squeeze(-1)  # delete last dimension to [B, N]

        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        # transform scores into probabilities, sum of weights = 1
        weights = torch.softmax(scores, dim=1)  # [B, N]

        pooled = torch.sum(x * weights.unsqueeze(-1), dim=1)

        if return_weights:
            return weights

        return pooled