# Neural Tumor Morphogenesis Network (NTMN)

## Topology-Preserving Brain Tumor Segmentation in Multimodal MRI

Official implementation of the paper:

**Neural Tumor Morphogenesis Network for Topology-Preserving Brain Tumor Segmentation in Multimodal MRI**

---

## Overview

Brain tumor segmentation from multimodal magnetic resonance imaging (MRI) plays a critical role in diagnosis, treatment planning, surgical guidance, and disease monitoring. Existing deep learning methods often formulate segmentation as a direct voxel-wise prediction task, which may result in fragmented tumor structures, disconnected edema regions, and unstable boundary delineation.

The proposed **Neural Tumor Morphogenesis Network (NTMN)** reformulates brain tumor segmentation as a progressive latent structural refinement process. Instead of generating segmentation masks through a single prediction step, NTMN iteratively evolves latent anatomical representations while preserving structural continuity, topological consistency, and segmentation reliability.

The framework integrates:

* Anatomical State Encoder (ASE)
* Tumor Evolution Dynamics Module (TEDM)
* Topology-Constrained Structural Field (TCSF)
* Probabilistic Stability Refinement (PSR)

The term *morphogenesis* in this framework refers to progressive latent structural evolution during segmentation refinement and does not represent biological tumor growth simulation.

---

## Framework Architecture

```text
Input MRI
     ¦
     v
Anatomical State Encoder (ASE)
     ¦
     v
Tumor Evolution Dynamics Module (TEDM)
     ¦
     v
Topology-Constrained Structural Field (TCSF)
     ¦
     v
Probabilistic Stability Refinement (PSR)
     ¦
     v
Final Segmentation
```

---

## Key Contributions

### 1. Progressive Structural Evolution

A recurrent structural evolution mechanism is introduced to iteratively stabilize tumor morphology during segmentation refinement.

### 2. Topology-Aware Segmentation

Persistent topology preservation is incorporated to reduce disconnected edema regions and fragmented tumor structures.

### 3. Uncertainty-Guided Refinement

Entropy-based uncertainty estimation selectively refines anatomically ambiguous regions and improves segmentation reliability.

### 4. Multi-Dataset Generalization

The proposed framework is evaluated across multiple brain tumor MRI datasets to demonstrate robustness under heterogeneous clinical conditions.

---

## Datasets

## Datasets

Experiments were conducted using publicly available multimodal brain tumor MRI datasets.

### 1. BraTS 2021

The Brain Tumor Segmentation (BraTS) 2021 benchmark provides expert-annotated multimodal MRI scans for glioma segmentation and remains one of the most widely used datasets for brain tumor analysis research.

Dataset Link:
https://www.med.upenn.edu/cbica/brats/

BraTS 2021 Challenge:
https://www.synapse.org/Synapse:syn25829067/wiki/

Reference:
U. Baid et al., *The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification*, 2021.

---

### 2. BraTS 2023

BraTS 2023 is a large-scale multi-institutional benchmark for brain tumor segmentation and analysis, providing multimodal MRI scans with expert annotations for robust tumor delineation research.

**Dataset Access:**
https://www.synapse.org/Synapse:syn51156910/wiki/622351

**Official BraTS Website:**
https://braintumorsegmentation.org/

**CBICA BraTS Portal:**
https://www.med.upenn.edu/cbica/brats/

Reference:
BraTS 2023 Challenge Dataset and Benchmark.

---

### 3. UCSF-PDGM (TCIA)

The University of California San Francisco Preoperative Diffuse Glioma MRI (UCSF-PDGM) dataset provides standardized preoperative glioma MRI scans, tumor segmentations, clinical information, and genomic characteristics.

Dataset Link:
https://www.cancerimagingarchive.net/collection/ucsf-pdgm/

Reference:
E. Calabrese et al., *The University of California San Francisco Preoperative Diffuse Glioma MRI Dataset*, Scientific Data, 2022.

---

### 4. UPenn-GBM (TCIA)

The UPenn-GBM dataset contains multi-parametric MRI scans, clinical outcomes, genomic information, and tumor segmentation labels for glioblastoma patients.

Dataset Link:
https://www.cancerimagingarchive.net/collection/upenn-gbm/

Reference:
The Cancer Imaging Archive (TCIA) UPenn-GBM Collection.

---

### 5. Figshare Brain Tumor Dataset

The Figshare Brain Tumor Dataset contains T1-weighted contrast-enhanced MRI images with tumor annotations and classification labels.

Dataset Link:
https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

Mirror Dataset:
https://www.kaggle.com/datasets/ashkhagan/figshare-brain-tumor-dataset

Reference:
Jun Cheng, Brain Tumor Dataset, Figshare.

---

## MRI Modalities

The proposed NTMN framework utilizes multimodal MRI inputs:

* T1-weighted MRI
* T1-weighted contrast-enhanced MRI (T1ce)
* T2-weighted MRI
* FLAIR MRI

All MRI volumes were preprocessed using normalization, resizing, intensity standardization, and structural augmentation before training.

---

## Dataset Directory Structure

```text
datasets/
¦
+-- BraTS2021/
+-- BraTS2023/
+-- UCSF_PDGM/
+-- UPenn_GBM/
+-- Figshare/
```

Example:

```text
datasets/
¦
+-- BraTS2021/
    ¦
    +-- images/
    +-- masks/
    +-- metadata/
```
---

## Repository Structure

```text
NTMN/
¦
+-- configs/
+-- datasets/
+-- evaluation/
+-- losses/
+-- models/
+-- training/
+-- utils/
¦
+-- train.py
+-- inference.py
+-- requirements.txt
+-- README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/username/NTMN.git
cd NTMN
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Run model training using:

```bash
python train.py
```

Example:

```bash
python train.py --epochs 150 --batch_size 8 --learning_rate 0.0001
```

---

## Inference

Run inference on a trained model:

```bash
python inference.py --image sample_mri.png
```

Example:

```bash
python inference.py \
--image sample_mri.png \
--model checkpoints/ntmn_best.pth
```

Generated outputs include:

* Segmentation map
* Overlay visualization
* Uncertainty map
* High-resolution qualitative figure

---

## Evaluation Metrics

Performance is evaluated using:

* Dice Similarity Coefficient (DSC)
* Intersection over Union (IoU)
* Hausdorff Distance (HD)
* Average Symmetric Surface Distance (ASSD)
* Sensitivity
* Specificity
* Precision

Statistical significance analysis is performed using paired Wilcoxon signed-rank tests.

---

## Reproducibility

To improve experimental reproducibility and reduce stochastic optimization bias, experiments are independently repeated across multiple random initialization seeds:

```text
42
123
999
```

All reported metrics correspond to the mean performance across repeated trials.

---

## Qualitative Analysis

The repository supports visualization of:

* Segmentation comparisons
* Structural evolution analysis
* Topology preservation analysis
* Uncertainty-guided refinement analysis
* Ablation studies

---

## Citation

If you use this repository in your research, please cite:

```bibtex
@article{NTMN2026,
  title={Neural Tumor Morphogenesis Network for Topology-Preserving Brain Tumor Segmentation in Multimodal MRI},
  author={Author Names},
  journal={Pattern Analysis and Applications},
  year={2026}
}
```

---

## License

This repository is released for academic and research purposes.

---

## Contact

For questions regarding the implementation or paper, please contact the corresponding author.
