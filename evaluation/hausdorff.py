import numpy as np
from scipy.spatial.distance import directed_hausdorff


def hausdorff_distance(
    prediction,
    target
):

    pred_points = np.argwhere(
        prediction > 0
    )

    target_points = np.argwhere(
        target > 0
    )

    hd1 = directed_hausdorff(
        pred_points,
        target_points
    )[0]

    hd2 = directed_hausdorff(
        target_points,
        pred_points
    )[0]

    return max(hd1, hd2)