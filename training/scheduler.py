import torch


def get_scheduler(

    optimizer,
    total_epochs=150

):

    scheduler = (

        torch.optim.lr_scheduler.CosineAnnealingLR(

            optimizer,

            T_max=total_epochs,

            eta_min=1e-6
        )

    )

    return scheduler