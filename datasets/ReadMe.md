Dataset Organization for NTMN
=============================

Expected Dataset Structure
--------------------------

BraTS2021/
¦
+-- Case_001/
¦   +-- t1.nii.gz
¦   +-- t1ce.nii.gz
¦   +-- t2.nii.gz
¦   +-- flair.nii.gz
¦   +-- seg.nii.gz
¦
+-- Case_002/
¦   +-- t1.nii.gz
¦   +-- t1ce.nii.gz
¦   +-- t2.nii.gz
¦   +-- flair.nii.gz
¦   +-- seg.nii.gz

Supported Datasets
------------------
- BraTS 2021
- BraTS 2023
- TCIA Glioma MRI Collection
- Figshare Brain Tumor Dataset

MRI Modalities
--------------
- T1
- T1ce
- T2
- FLAIR

Preprocessing
-------------
- Z-score normalization
- Intensity clipping
- Center cropping
- Image resizing

Augmentation
------------
- Rotation
- Horizontal flip
- Vertical flip
- Elastic deformation
- Intensity augmentation

Additional Processing
---------------------
- Entropy-based uncertainty estimation
- Connected component analysis
- Topology-aware target generation