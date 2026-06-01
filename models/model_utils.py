import torch


def initialize_weights(model):

    for module in model.modules():

        if isinstance(
            module,
            torch.nn.Conv2d
        ):

            torch.nn.init.kaiming_normal_(
                module.weight
            )