import torch


def smoothness_loss(prediction):

    dx = torch.abs(
        prediction[:, :, :, 1:] -
        prediction[:, :, :, :-1]
    )

    dy = torch.abs(
        prediction[:, :, 1:, :] -
        prediction[:, :, :-1, :]
    )

    loss = dx.mean() + dy.mean()

    return loss