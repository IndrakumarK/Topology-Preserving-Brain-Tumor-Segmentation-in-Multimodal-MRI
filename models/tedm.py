import torch
import torch.nn as nn

from convgru import ConvGRU


class TEDM(nn.Module):

    def __init__(
        self,
        hidden_channels=256,
        iterations=4
    ):

        super(TEDM, self).__init__()

        self.iterations = iterations

        self.convgru = ConvGRU(
            hidden_channels
        )

        self.refinement = nn.Conv2d(
            hidden_channels,
            hidden_channels,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        hidden_state = None

        structural_state = x

        for _ in range(self.iterations):

            hidden_state = self.convgru(
                structural_state,
                hidden_state
            )

            delta = self.refinement(
                hidden_state
            )

            structural_state = (
                structural_state +
                delta
            )

        return structural_state