import torch
import torch.nn as nn

from topology_module import TopologyModule


class TCSF(nn.Module):

    def __init__(self):

        super(TCSF, self).__init__()

        self.topology_module = TopologyModule()

    def forward(self, x):

        topology_features = self.topology_module(
            x
        )

        refined = x + topology_features

        return refined