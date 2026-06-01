from skimage.measure import label
from skimage.segmentation import find_boundaries


def connected_components(mask):

    labeled_mask = label(mask)

    return labeled_mask


def extract_boundary(mask):

    boundary = find_boundaries(mask)

    return boundary