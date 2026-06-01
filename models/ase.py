import torch
import torch.nn as nn

from encoder import CNNEncoder
from transformer_block import TransformerBlock


class ASE(nn.Module):

    def __init__(self):

        super(ASE, self).__init__()

        self.encoder = CNNEncoder()

        self.transformer = TransformerBlock()

    def forward(self, x):

        features = self.encoder(x)

        contextual_features = self.transformer(
            features
        )

        return contextual_features