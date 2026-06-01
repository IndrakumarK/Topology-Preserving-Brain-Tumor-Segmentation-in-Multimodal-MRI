import torch


def topology_loss(
    predicted_topology,
    ground_truth_topology
):

    loss = torch.norm(

        predicted_topology -
        ground_truth_topology,

        p=2
    )

    return loss