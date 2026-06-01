import torch
import torch.nn as nn

from uncertainty_module import (
    UncertaintyModule
)


class PSR(nn.Module):

    def __init__(self):

        super(PSR, self).__init__()

        self.uncertainty = (
            UncertaintyModule()
        )

        self.refinement = nn.Sequential(

            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                256,
                256,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):

        uncertainty_map = self.uncertainty(x)

        refined = (

            x * (1 - uncertainty_map)

        ) + self.refinement(x)

        return refined