import torch


def morphology_loss(
    current_state,
    previous_state
):

    loss = torch.mean(

        torch.abs(
            current_state -
            previous_state
        )

    )

    return loss