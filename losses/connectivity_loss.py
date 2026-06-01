import torch


def connectivity_loss(
    predicted_components,
    target_components
):

    loss = torch.mean(

        torch.abs(
            predicted_components -
            target_components
        )

    )

    return loss