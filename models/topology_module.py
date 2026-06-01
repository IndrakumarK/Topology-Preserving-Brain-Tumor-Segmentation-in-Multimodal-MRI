import torch
import torch.nn as nn


class TopologyModule(nn.Module):

    def __init__(self):

        super(TopologyModule, self).__init__()

        self.refinement = nn.Conv2d(
            256,
            256,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        return self.refinement(x)