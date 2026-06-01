import numpy as np


def sensitivity(
    prediction,
    target
):

    tp = np.sum(
        (prediction == 1) &
        (target == 1)
    )

    fn = np.sum(
        (prediction == 0) &
        (target == 1)
    )

    return tp / (tp + fn + 1e-8)


def specificity(
    prediction,
    target
):

    tn = np.sum(
        (prediction == 0) &
        (target == 0)
    )

    fp = np.sum(
        (prediction == 1) &
        (target == 0)
    )

    return tn / (tn + fp + 1e-8)