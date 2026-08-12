"""
model architecure of the temporal transformer

inspired by
https://github.com/facebookresearch/TimeSformer/blob/main/timesformer/models/vit.py
https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/vision_transformer.py
Attention is all you need
Difference: My input consists of sequence embeddings



"""



import torch
import torch.nn as nn

from src.transformer.model.attn import TemporalSelfAttention
from src.transformer.model.positional_encoding import tAPE


class FFN(nn.Module):
    """
    After attention:
    Feedforward block:
    Linear -> GELU -> Dropout -> Linear -> Dropout
    """
    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, dim_feedforward)  # Expanding linear layer to have more possible feature combinations
        self.act = nn.GELU()        # Gaussian Error Linear Unit, activation function, element-wise
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim_feedforward, d_model)  # compressing linear layer
        self.drop2 = nn.Dropout(dropout)

    # x.shape = [B, N, D]
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class TemporalTransformerLayer(nn.Module):
    """
    Transformer layer

    input x.shape = [B,T,D]
    
    Structure:
        x = x + Attention(LN(x))    new representation = old representation + attention update
        x = x + FFN(LN(x))
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        qkv_bias: bool = False,
    ):
        super().__init__()

        # layer norm
        # normalize every token over feature dimension
        self.norm1 = nn.LayerNorm(d_model)
        # attention layer
        self.attn = TemporalSelfAttention(
            dim=d_model,
            num_heads=nhead,
            qkv_bias=qkv_bias,
            attn_drop=dropout,
            proj_drop=dropout,
            return_attn=False,
        )

        # layer norm
        self.norm2 = nn.LayerNorm(d_model)
        # tokenwise feed forward
        self.ffn = FFN(
            d_model=d_model,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        x: [B, N, D]
        mask: [B, N] with True = valid frame, False = padding
        """
        # Pre-norm attention + residual
        if return_attn:
            attn_out, attn_map = self.attn(self.norm1(x), mask=mask, return_attn=True)
            x = x + attn_out
        else:
            x = x + self.attn(self.norm1(x), mask=mask, return_attn=False)
            attn_map = None

        # Pre-norm FFN + residual
        x = x + self.ffn(self.norm2(x))

        # possibility to return attention matrix
        if return_attn:
            return x, attn_map  # attn_map : [B, heads, N, N]
        return x

class TemporalTransformerEncoder(nn.Module):
    """
    Temporal transformer encoder

    Joins different layer to encoder

    Input:
        x    : [B, N, input_dim]            input_dim = dimension of frame embedding
        mask : [B, N] with True = valid frame, False = padding

    Output:
        x    : [B, N, d_model]              d_model = internal dimension of transformer
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        max_len: int,
        qkv_bias: bool,
    ):
        super().__init__()

        # optional projection if input_dim != d_model
        self.input_proj = (
            nn.Identity() if input_dim == d_model else nn.Linear(input_dim, d_model)
        )

        self.pos_encoding = tAPE(
            d_model=d_model,
            dropout=dropout,
            max_len=max_len,
        )

# transformer layer blocks
        self.blocks = nn.ModuleList([
            TemporalTransformerLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                qkv_bias=qkv_bias,
            )
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        """
        x: [B, N, input_dim]
        mask: [B, N]
        """
        x = self.input_proj(x)    # [B, N, d_model]
        x = self.pos_encoding(x)  # [B, N, d_model]

        attn_maps = []

        for block in self.blocks:
            if return_attn:
                x, attn_map = block(x, mask=mask, return_attn=True)
                attn_maps.append(attn_map)
            else:
                x = block(x, mask=mask, return_attn=False)

        x = self.norm(x)

        if return_attn:
            return x, attn_maps
        return x
    

