import numpy as np
from scipy.ndimage import distance_transform_edt


def assd_score(
    prediction,
    target
):

    prediction = prediction.astype(bool)

    target = target.astype(bool)

    dt_pred = distance_transform_edt(
        ~prediction
    )

    dt_target = distance_transform_edt(
        ~target
    )

    assd = (

        dt_target[prediction].mean() +
        dt_pred[target].mean()

    ) / 2.0

    return assd