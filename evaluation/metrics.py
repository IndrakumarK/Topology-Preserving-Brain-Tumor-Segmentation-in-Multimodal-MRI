from dice import dice_score
from iou import iou_score
from hausdorff import hausdorff_distance
from assd import assd_score


def evaluate_metrics(
    prediction,
    target
):

    results = {

        "DSC": dice_score(
            prediction,
            target
        ),

        "IoU": iou_score(
            prediction,
            target
        ),

        "HD": hausdorff_distance(
            prediction,
            target
        ),

        "ASSD": assd_score(
            prediction,
            target
        )

    }

    return results