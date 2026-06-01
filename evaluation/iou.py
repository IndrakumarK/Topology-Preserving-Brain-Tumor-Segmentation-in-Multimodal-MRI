import numpy as np


def iou_score(
    prediction,
    target,
    smooth=1e-8
):

    prediction = prediction.flatten()

    target = target.flatten()

    intersection = np.sum(
        prediction * target
    )

    union = (

        np.sum(prediction) +
        np.sum(target) -
        intersection

    )

    iou = (
        intersection + smooth
    ) / (
        union + smooth
    )

    return iou