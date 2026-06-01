import torch


scaler = torch.cuda.amp.GradScaler()


def mixed_precision_step(

    loss,
    optimizer

):

    scaler.scale(loss).backward()

    scaler.step(optimizer)

    scaler.update()