import torch
import torch.nn as nn


class TransformerBlock(nn.Module):

    def __init__(
        self,
        embed_dim=256,
        num_heads=8
    ):

        super(TransformerBlock, self).__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim,
            num_heads
        )

    def forward(self, x):

        return x