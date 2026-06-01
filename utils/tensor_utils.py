import torch


def detach_tensor(tensor):

    return tensor.detach().cpu()


def tensor_to_numpy(tensor):

    return tensor.detach().cpu().numpy()