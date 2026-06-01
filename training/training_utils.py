import torch


def move_to_device(

    tensor,
    device

):

    return tensor.to(device)


def count_parameters(model):

    return sum(

        parameter.numel()

        for parameter in model.parameters()

        if parameter.requires_grad
    )