import torch
import torch.nn as nn


class CNNEncoder(nn.Module):

    def __init__(self):

        super(CNNEncoder, self).__init__()

        self.encoder = nn.Sequential(

            nn.Conv2d(
                4,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(128),

            nn.ReLU()
        )

    def forward(self, x):

        return self.encoder(x)