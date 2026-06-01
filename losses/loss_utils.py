import torch


def l1_loss(
    prediction,
    target
):

    return torch.mean(
        torch.abs(
            prediction - target
        )
    )


def l2_loss(
    prediction,
    target
):

    return torch.mean(
        (prediction - target) ** 2
    )