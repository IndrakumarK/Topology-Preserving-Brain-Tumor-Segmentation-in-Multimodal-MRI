import os
import cv2
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt

from models.ntmn import NTMN

from utils.gpu_utils import get_device

from datasets.preprocessing import (
    zscore_normalize,
    resize_image
)

# ==========================================================
# ARGUMENT PARSER
# ==========================================================
parser = argparse.ArgumentParser(

    description="NTMN Brain Tumor Segmentation Inference"

)

parser.add_argument(

    "--image",
    type=str,
    required=True,
    help="Path to input MRI image"

)

parser.add_argument(

    "--model",
    type=str,
    default="checkpoints/ntmn_best.pth",
    help="Path to trained NTMN model"

)

parser.add_argument(

    "--output",
    type=str,
    default="outputs",
    help="Output directory"

)

args = parser.parse_args()

# ==========================================================
# CONFIGURATION
# ==========================================================
INPUT_IMAGE_PATH = args.image

MODEL_PATH = args.model

OUTPUT_DIR = args.output

IMAGE_SIZE = 224

# ==========================================================
# SEGMENTATION COLORS
# ==========================================================
CLASS_COLORS = {

    0: [0, 0, 0],          # Background

    1: [255, 0, 0],        # Necrotic Core

    2: [0, 255, 0],        # Edema

    3: [255, 255, 0]       # Enhancing Tumor
}

# ==========================================================
# CREATE OUTPUT DIRECTORY
# ==========================================================
os.makedirs(

    OUTPUT_DIR,
    exist_ok=True

)

# ==========================================================
# DEVICE
# ==========================================================
device = get_device()

print(f"\nUsing Device: {device}")

# ==========================================================
# LOAD MODEL
# ==========================================================
model = NTMN()

checkpoint = torch.load(

    MODEL_PATH,
    map_location=device

)

# ==========================================================
# SUPPORT BOTH CHECKPOINT FORMATS
# ==========================================================
if "model_state_dict" in checkpoint:

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

else:

    model.load_state_dict(checkpoint)

model = model.to(device)

model.eval()

print("\nNTMN Model Loaded Successfully.")

# ==========================================================
# LOAD INPUT MRI
# ==========================================================
image = cv2.imread(

    INPUT_IMAGE_PATH,
    cv2.IMREAD_GRAYSCALE

)

if image is None:

    raise FileNotFoundError(

        f"\nInput image not found:\n{INPUT_IMAGE_PATH}"

    )

print("\nInput MRI Loaded Successfully.")

# ==========================================================
# STORE ORIGINAL IMAGE
# ==========================================================
original_image = image.copy()

# ==========================================================
# PREPROCESSING
# ==========================================================
image = resize_image(

    image,
    IMAGE_SIZE

)

image = zscore_normalize(image)

# ==========================================================
# PLACEHOLDER MULTIMODAL STACKING
# ==========================================================
# Expected modality order:
# [T1, T1ce, T2, FLAIR]
#
# Replace this placeholder with actual
# multimodal MRI inputs during deployment.

image = np.stack(

    [image, image, image, image],

    axis=0

)

# ==========================================================
# TO TENSOR
# ==========================================================
image_tensor = torch.tensor(

    image,
    dtype=torch.float32

).unsqueeze(0)

image_tensor = image_tensor.to(device)

# ==========================================================
# INFERENCE
# ==========================================================
with torch.no_grad():

    logits = model(image_tensor)

    probabilities = torch.softmax(

        logits,
        dim=1

    )

    prediction = torch.argmax(

        probabilities,
        dim=1

    )

# ==========================================================
# UNCERTAINTY MAP
# ==========================================================
uncertainty_map = -torch.sum(

    probabilities *
    torch.log(probabilities + 1e-8),

    dim=1

)

# ==========================================================
# TO NUMPY
# ==========================================================
prediction = prediction.squeeze().cpu().numpy()

uncertainty_map = (

    uncertainty_map
    .squeeze()
    .cpu()
    .numpy()

)

# ==========================================================
# CREATE SEGMENTATION MAP
# ==========================================================
segmentation_map = np.zeros(

    (
        prediction.shape[0],
        prediction.shape[1],
        3
    ),

    dtype=np.uint8
)

for class_index, color in CLASS_COLORS.items():

    segmentation_map[
        prediction == class_index
    ] = color

# ==========================================================
# ENHANCE SEGMENTATION COLORS
# ==========================================================
hsv = cv2.cvtColor(

    segmentation_map,
    cv2.COLOR_RGB2HSV

)

# Increase saturation
hsv[:, :, 1] = np.clip(

    hsv[:, :, 1] * 1.8,
    0,
    255

)

# Increase brightness
hsv[:, :, 2] = np.clip(

    hsv[:, :, 2] * 1.2,
    0,
    255

)

segmentation_map = cv2.cvtColor(

    hsv,
    cv2.COLOR_HSV2RGB

)

# ==========================================================
# OVERLAY VISUALIZATION
# ==========================================================
overlay = cv2.cvtColor(

    original_image,
    cv2.COLOR_GRAY2RGB

)

overlay = cv2.resize(

    overlay,
    (IMAGE_SIZE, IMAGE_SIZE)

)

overlay = cv2.addWeighted(

    overlay,
    0.6,

    segmentation_map,
    0.4,

    0

)

# ==========================================================
# NORMALIZE UNCERTAINTY MAP
# ==========================================================
uncertainty_map = cv2.normalize(

    uncertainty_map,
    None,
    0,
    255,
    cv2.NORM_MINMAX

).astype(np.uint8)

uncertainty_colormap = cv2.applyColorMap(

    uncertainty_map,
    cv2.COLORMAP_JET

)

uncertainty_colormap = cv2.cvtColor(

    uncertainty_colormap,
    cv2.COLOR_BGR2RGB

)

# ==========================================================
# SAVE OUTPUTS
# ==========================================================
segmentation_path = os.path.join(

    OUTPUT_DIR,
    "segmentation_output.png"

)

overlay_path = os.path.join(

    OUTPUT_DIR,
    "overlay_output.png"

)

uncertainty_path = os.path.join(

    OUTPUT_DIR,
    "uncertainty_map.png"

)

cv2.imwrite(

    segmentation_path,

    cv2.cvtColor(
        segmentation_map,
        cv2.COLOR_RGB2BGR
    )

)

cv2.imwrite(

    overlay_path,

    cv2.cvtColor(
        overlay,
        cv2.COLOR_RGB2BGR
    )

)

cv2.imwrite(

    uncertainty_path,

    cv2.cvtColor(
        uncertainty_colormap,
        cv2.COLOR_RGB2BGR
    )

)

# ==========================================================
# VISUALIZATION
# ==========================================================
fig, axes = plt.subplots(

    1,
    4,

    figsize=(24, 6),

    facecolor='white'

)

# ----------------------------------------------------------
# INPUT MRI
# ----------------------------------------------------------
axes[0].imshow(

    original_image,
    cmap='gray'

)

axes[0].set_title(

    "Input MRI",

    fontsize=18,
    fontweight='bold'

)

axes[0].axis("off")

# ----------------------------------------------------------
# SEGMENTATION
# ----------------------------------------------------------
axes[1].imshow(

    segmentation_map

)

axes[1].set_title(

    "NTMN Segmentation",

    fontsize=18,
    fontweight='bold'

)

axes[1].axis("off")

# ----------------------------------------------------------
# OVERLAY
# ----------------------------------------------------------
axes[2].imshow(

    overlay

)

axes[2].set_title(

    "Overlay Visualization",

    fontsize=18,
    fontweight='bold'

)

axes[2].axis("off")

# ----------------------------------------------------------
# UNCERTAINTY MAP
# ----------------------------------------------------------
axes[3].imshow(

    uncertainty_colormap

)

axes[3].set_title(

    "Uncertainty Map",

    fontsize=18,
    fontweight='bold'

)

axes[3].axis("off")

# ==========================================================
# LAYOUT
# ==========================================================
plt.subplots_adjust(

    wspace=0.02

)

# ==========================================================
# SAVE FIGURE
# ==========================================================
figure_path = os.path.join(

    OUTPUT_DIR,
    "ntmn_inference_visualization.png"

)

plt.savefig(

    figure_path,

    dpi=1200,

    bbox_inches='tight',

    pad_inches=0.02,

    facecolor='white'

)

# ==========================================================
# SHOW RESULTS
# ==========================================================
plt.show()

# ==========================================================
# FINAL OUTPUT
# ==========================================================
print("\nInference Completed Successfully.")

print(f"\nSegmentation Saved At:\n{segmentation_path}")

print(f"\nOverlay Saved At:\n{overlay_path}")

print(f"\nUncertainty Map Saved At:\n{uncertainty_path}")

print(f"\nVisualization Figure Saved At:\n{figure_path}")