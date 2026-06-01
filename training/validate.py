import torch


def validate_model(

    model,
    dataloader,
    device

):

    model.eval()

    validation_loss = 0.0

    with torch.no_grad():

        for batch in dataloader:

            images, masks = batch

            images = images.to(device)

            masks = masks.to(device)

            predictions = model(images)

            loss = torch.mean(

                (predictions - masks) ** 2

            )

            validation_loss += loss.item()

    validation_loss /= len(dataloader)

    return {

        "validation_loss": validation_loss

    }