import torch


def uncertainty_loss(
    uncertainty_map,
    dice_component,
    ce_component
):

    weighted_loss = torch.mean(

        uncertainty_map *
        (
            dice_component +
            ce_component
        )

    )

    return weighted_loss