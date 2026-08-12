import torch
import torch.nn as nn

from src.transformer.model.pooling import MeanPooling, AttentionPooling


class TemporalClassificationHead(nn.Module):
    """
    Classification head

    Input coming from transformer encoder:
        x.shape    : [B, N, D]
        mask : [B, N] with True = valid frame, False = padding

    Output:
        logits.shape : [B, num_classes]         --> 1 prediction per video
    """

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        dropout: float,
        pooling="mean",
        head_layers="linear",
    ):
        super().__init__()

        if pooling == "mean":
            self.pool = MeanPooling()

        elif pooling == "attention":
            self.pool = AttentionPooling(d_model)

        else:
            raise ValueError("unknown pooling type")

        if head_layers == "linear":
            # classification head on whole video
            self.head = nn.Sequential(  # nn.Sequential = Sequential container for sequence of modules
                nn.LayerNorm(d_model),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )

        elif head_layers == "mlp":
            self.head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )

        else:
            raise ValueError("unknown head_layers type")

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x:    [B, N, D]
            mask: [B, N]

        Returns:
            logits: [B, num_classes]
        """
        pooled = self.pool(x, mask)  # [B, D]
        logits = self.head(pooled)               # [B, num_classes]
        return logits