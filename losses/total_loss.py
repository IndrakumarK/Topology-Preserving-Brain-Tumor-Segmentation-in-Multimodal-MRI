from dice_loss import dice_loss
from morphology_loss import morphology_loss
from topology_loss import topology_loss
from connectivity_loss import connectivity_loss
from smoothness_loss import smoothness_loss
from uncertainty_loss import uncertainty_loss


def total_ntmn_loss(

    dice_component,
    morphology_component,
    topology_component,
    connectivity_component,
    smoothness_component,
    uncertainty_component,

    lambda_dice=1.0,
    lambda_morph=0.2,
    lambda_topology=0.3,
    lambda_connectivity=0.2,
    lambda_smoothness=0.1,
    lambda_uncertainty=0.2
):

    total_loss = (

        lambda_dice * dice_component +

        lambda_morph * morphology_component +

        lambda_topology * topology_component +

        lambda_connectivity * connectivity_component +

        lambda_smoothness * smoothness_component +

        lambda_uncertainty * uncertainty_component
    )

    return total_loss