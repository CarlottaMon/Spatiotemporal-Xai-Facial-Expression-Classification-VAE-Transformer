import torch
import torch.nn as nn

from src.transformer.model.temporal_transformer import TemporalTransformerEncoder
from src.transformer.model.classification_head import TemporalClassificationHead


class TemporalTransformerClassifier(nn.Module): 
    """
    Wrapper
    Full hybrid model:
    temporal transformer encoder + classifier head
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        num_classes: int,
        max_len: int,
        qkv_bias: bool, # either qkv weight matrix or qkv weight matrix + bias
        pooling: str,
        head_layers: str,
    ):
        super().__init__()

        # build encoder
        self.encoder = TemporalTransformerEncoder(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_len=max_len,
            qkv_bias=qkv_bias,
        )

        # build classifier
        self.classifier = TemporalClassificationHead(
            d_model=d_model,
            num_classes=num_classes,
            dropout=dropout,
            pooling=pooling,
            head_layers=head_layers,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        if return_attn:
            encoded, attn_maps = self.encoder(x, mask=mask, return_attn=True)
            logits = self.classifier(encoded, mask=mask)
            return logits, attn_maps

        encoded = self.encoder(x, mask=mask, return_attn=False)
        logits = self.classifier(encoded, mask=mask)
        return logits