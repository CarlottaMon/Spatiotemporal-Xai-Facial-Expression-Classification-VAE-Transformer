import torch.nn as nn

"""
Based on TimeSformer Attention: timesformer/models/vit.py
https://github.com/facebookresearch/TimeSformer/blob/main/timesformer/models/vit.py


Multihead-Attention

Input: x.shape = [B, N, D] 

variables
B = Batch size
H = Heads
N = Number of tokens (Frames) per sequence
Hd = Head dimension

"Attention is all you need" (Vaswani et. a., 2017); Attention formula:
Attention(Q, K, V ) = softmax(QK^T / √ d_k)V
"""
class TemporalSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=4,    # attention heads
        qkv_bias=False, # bias for query, key, value
        qk_scale=None,  # scale factor for attention dot product
        attn_drop=0.0,  # drop-out on attn weights after softmax
        proj_drop=0.0,  # drop-out on output projection of attention
        return_attn=False,  # return attention mask
    ):
        super().__init__()  # constructor of nn.Module
        self.num_heads = num_heads
        self.return_attn = return_attn

        head_dim = dim // num_heads     # dimensions are evenly distributed between heads
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.scale = qk_scale or head_dim ** -0.5   # scaling stabilizes dot products between query and key to not become extrem (Scaled Dot-Product in "Attention is all you need")

        # linear layer
        # Query Key Value projection, 3 matrices Q,K,V
        # linear layer, that converts input vector to Q,K,V
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)   # matrixmultiplication, 3 dimensions for each Q,K,V; e.g. 256-->768
        self.attn_drop = nn.Dropout(attn_drop)

        # linear projection
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None, return_attn=None):
        """
        x:    [B, N, D]     input sequence
        mask: [B, T] with True = valid frame, False = padding
        """
        if return_attn is None:
            return_attn = self.return_attn

        B, N, D = x.shape   # e.g. x.shape = [16, 40, 256] to B = 16, N = 40. D = 256

        # calculate QKV and reshape
        # H = number of heads
        # Hd = Dimension per Head
        # reshape: splits the embedding dimension into Q,K,V and multiple heads: Q,K,V with 4 heads and 64 dimensions/values
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, D // self.num_heads) # self: [16, 40, 768]; reshape: [16,40,3,4,64]; 3 = Q,K,V 4 = heads; 64 = dimension per head
        qkv = qkv.permute(2, 0, 3, 1, 4)   # [B, N, 3, H, Hd] to [3, B, H, N, Hd]
        q, k, v = qkv[0], qkv[1], qkv[2]   # q,k,v = [B, H, N, Hd]

        # calculate attention scores/frame to frame relevance
        # k.transpose: [B, H, N, Hd] to [B, H, Hd, N]
        # [B, H, N, Hd] @ [B, H, Hd, N] --> for every frame and head a matrix
        attn = (q @ k.transpose(-2, -1)) * self.scale
        # result [B, H, N, N]

        if mask is not None:
            # mask: [B, N] -> [B, 1, 1, N] to fit attention Matrix of [B, H, N, N]
            # ~ negates boolean values, so False -> True and True -> False
            key_mask = ~mask[:, None, None, :]   # True where padding should be ignored
            attn = attn.masked_fill(key_mask, float("-inf"))    # tensor-function: everywhere where True substitute with value -> when padding = -inf -> no weight

        # convert into probabilities (between 0 and 1, sum of softmax-dim = 1)
        attn = attn.softmax(dim=-1) # softmax on last dimension (N)
        attn = self.attn_drop(attn) # drop out on attention weights
        # attn: # [B,H,N,N] @ [B,H,N,Hd] -> [B,H,N,Hd]
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        out = self.proj_drop(out)

        if return_attn:
            return out, attn
        return out