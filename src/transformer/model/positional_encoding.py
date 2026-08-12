import math
import torch
import torch.nn as nn

"""calculate positional encoding for transformer input:
tAPE - Time Absolute Positional Encoding (for time-series classification)
based on paper:
https://arxiv.org/pdf/2305.16642
adapted to MA
"""


class tAPE(nn.Module):
    """
    tAPE – Time Absolute Positional Encoding

    Input:
        x : Tensor [B, T, D]        --> [Batch size, sequence lenth/frames per video, embedding dimension]
    
    Output:
        Tensor [B, T, D]


    variables:
    d_model = Embedding dimension
    dropout = mitigate overfitting
    max_len = maximal sequence length
    scale factor = optional
    
    """

    def __init__(self, d_model, dropout=0.1, max_len=512, scale_factor=1.0):
        super(tAPE, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)  # positional encoding, build matrix pe.shape = [max_len, d_model] --> column = dimension, row = position in video
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1) # position = index of frame
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # create frequences for sinus function, every dimension has a different sequence

        # calculate for every second posit (index of frame):
            # sin(position * frequency)
            # cos(position * frequency)
        # so that: dim 0 -> sin, dim 1 -> cos, dim 2 -> sin, dim 3 -> cos
        pe[:, 0::2] = torch.sin((position * div_term)*(d_model/max_len))
        pe[:, 1::2] = torch.cos((position * div_term)*(d_model/max_len))
        pe = scale_factor * pe.unsqueeze(0) # [max_len, d_model] --> [1, max_len, d_model]; 1 = artifical batch dimension
        self.register_buffer('pe', pe)  # this stores the variable in the state_dict (used for non-trainable variables)

    def forward(self, x):
        r"""Inputs of forward function
        Args:
            x: the sequence fed to the positional encoder model (required).
        Shape:
            x: [batch size, sequence length, embed dim]
            output: [batch size, sequence length, embed dim]
        """
        T = x.size(1)   # calculate real sequence lenth (changed to original paper)
        x = x + self.pe[:, :T, :]   # only use relevant part of the postion matrix (real sequence length, all the fames in batch)

        return self.dropout(x)

