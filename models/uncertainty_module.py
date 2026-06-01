import torch
import torch.nn as nn


class UncertaintyModule(nn.Module):

    def __init__(self):

        super(UncertaintyModule, self).__init__()

    def forward(self, x):

        probabilities = torch.softmax(
            x,
            dim=1
        )

        uncertainty = -torch.sum(

            probabilities *
            torch.log(
                probabilities + 1e-8
            ),

            dim=1,
            keepdim=True
        )

        return uncertainty