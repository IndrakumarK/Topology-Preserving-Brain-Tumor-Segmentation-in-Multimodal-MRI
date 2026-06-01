import torch
import torch.nn as nn


class Decoder(nn.Module):

    def __init__(self):

        super(Decoder, self).__init__()

        self.decoder = nn.Sequential(

            nn.Conv2d(
                256,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                128,
                4,
                kernel_size=1
            )
        )

    def forward(self, x):

        return self.decoder(x)