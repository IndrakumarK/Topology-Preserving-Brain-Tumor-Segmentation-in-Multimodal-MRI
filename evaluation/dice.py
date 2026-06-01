import numpy as np


def dice_score(
    prediction,
    target,
    smooth=1e-8
):

    prediction = prediction.flatten()

    target = target.flatten()

    intersection = np.sum(
        prediction * target
    )

    dice = (

        2.0 * intersection + smooth

    ) / (

        np.sum(prediction) +
        np.sum(target) +
        smooth

    )

    return dice