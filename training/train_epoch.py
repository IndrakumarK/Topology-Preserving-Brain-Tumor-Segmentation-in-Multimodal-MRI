import torch


def train_one_epoch(

    model,
    dataloader,
    optimizer,
    device

):

    model.train()

    total_loss = 0.0

    for batch in dataloader:

        images, masks = batch

        images = images.to(device)

        masks = masks.to(device)

        optimizer.zero_grad()

        predictions = model(images)

        loss = torch.mean(

            (predictions - masks) ** 2

        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = (

        total_loss / len(dataloader)

    )

    return average_loss