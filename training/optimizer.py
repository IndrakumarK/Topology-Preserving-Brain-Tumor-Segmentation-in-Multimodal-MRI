import torch


def get_optimizer(

    model,
    learning_rate=1e-4,
    weight_decay=1e-5

):

    optimizer = torch.optim.AdamW(

        model.parameters(),

        lr=learning_rate,

        weight_decay=weight_decay

    )

    return optimizer