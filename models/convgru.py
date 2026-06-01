import torch
import torch.nn as nn


class ConvGRU(nn.Module):

    def __init__(
        self,
        channels
    ):

        super(ConvGRU, self).__init__()

        self.update_gate = nn.Conv2d(
            channels * 2,
            channels,
            kernel_size=3,
            padding=1
        )

        self.reset_gate = nn.Conv2d(
            channels * 2,
            channels,
            kernel_size=3,
            padding=1
        )

    def forward(
        self,
        x,
        hidden
    ):

        if hidden is None:

            hidden = torch.zeros_like(x)

        combined = torch.cat(
            [x, hidden],
            dim=1
        )

        update = torch.sigmoid(
            self.update_gate(combined)
        )

        reset = torch.sigmoid(
            self.reset_gate(combined)
        )

        hidden = (
            (1 - update) * hidden +
            update * x
        )

        return hidden