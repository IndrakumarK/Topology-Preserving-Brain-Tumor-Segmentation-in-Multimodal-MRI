import torch


def to_tensor(image):

    tensor = torch.tensor(
        image,
        dtype=torch.float32
    )

    return tensor


def normalize_tensor(tensor):

    normalized = (
        tensor - tensor.mean()
    ) / (tensor.std() + 1e-8)

    return normalized