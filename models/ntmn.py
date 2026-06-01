import torch
import torch.nn as nn

from ase import ASE
from tedm import TEDM
from tcsf import TCSF
from psr import PSR


class NTMN(nn.Module):

    def __init__(self):

        super(NTMN, self).__init__()

        self.ase = ASE()

        self.tedm = TEDM()

        self.tcsf = TCSF()

        self.psr = PSR()

    def forward(self, x):

        anatomical_features = self.ase(x)

        structural_state = self.tedm(
            anatomical_features
        )

        topology_refined = self.tcsf(
            structural_state
        )

        refined_output = self.psr(
            topology_refined
        )

        return refined_output