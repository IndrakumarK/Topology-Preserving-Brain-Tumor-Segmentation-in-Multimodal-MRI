import torch


def save_checkpoint(

    model,
    optimizer,
    epoch,
    path

):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
        model.state_dict(),

        "optimizer_state_dict":
        optimizer.state_dict()

    }

    torch.save(
        checkpoint,
        path
    )


def load_checkpoint(

    model,
    optimizer,
    path

):

    checkpoint = torch.load(path)

    model.load_state_dict(

        checkpoint["model_state_dict"]

    )

    optimizer.load_state_dict(

        checkpoint["optimizer_state_dict"]

    )

    return checkpoint["epoch"]