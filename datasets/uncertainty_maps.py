import numpy as np


def entropy_uncertainty_map(probabilities):

    uncertainty = -np.sum(

        probabilities *
        np.log(probabilities + 1e-8),

        axis=0
    )

    return uncertainty