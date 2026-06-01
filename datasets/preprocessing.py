import cv2
import numpy as np


def zscore_normalize(image):

    mean = image.mean()

    std = image.std()

    normalized = (
        image - mean
    ) / (std + 1e-8)

    return normalized


def intensity_clipping(
    image,
    min_value=-5,
    max_value=5
):

    image = np.clip(
        image,
        min_value,
        max_value
    )

    return image


def resize_image(
    image,
    size=224
):

    resized = cv2.resize(
        image,
        (size, size),
        interpolation=cv2.INTER_CUBIC
    )

    return resized


def center_crop(
    image,
    crop_size=224
):

    h, w = image.shape[:2]

    start_h = h // 2 - crop_size // 2

    start_w = w // 2 - crop_size // 2

    cropped = image[
        start_h:start_h + crop_size,
        start_w:start_w + crop_size
    ]

    return cropped