import torch


def dice_loss(
    prediction,
    target,
    smooth=1e-6
):

    prediction = prediction.contiguous()

    target = target.contiguous()

    intersection = (
        prediction * target
    ).sum()

    denominator = (

        prediction.sum() +
        target.sum()

    )

    dice = (

        2.0 * intersection + smooth

    ) / (

        denominator + smooth

    )

    return 1.0 - dice