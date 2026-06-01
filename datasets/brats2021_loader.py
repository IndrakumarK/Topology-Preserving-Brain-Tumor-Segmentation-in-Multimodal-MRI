import os
import nibabel as nib
import numpy as np


class BraTS2021Loader:

    def __init__(self, dataset_dir):

        self.dataset_dir = dataset_dir

        self.case_list = sorted(
            os.listdir(dataset_dir)
        )

    def load_case(self, case_name):

        case_path = os.path.join(
            self.dataset_dir,
            case_name
        )

        t1 = nib.load(
            os.path.join(case_path, "t1.nii.gz")
        ).get_fdata()

        t1ce = nib.load(
            os.path.join(case_path, "t1ce.nii.gz")
        ).get_fdata()

        t2 = nib.load(
            os.path.join(case_path, "t2.nii.gz")
        ).get_fdata()

        flair = nib.load(
            os.path.join(case_path, "flair.nii.gz")
        ).get_fdata()

        mask = nib.load(
            os.path.join(case_path, "seg.nii.gz")
        ).get_fdata()

        image = np.stack(
            [t1, t1ce, t2, flair],
            axis=0
        )

        return image, mask

    def __len__(self):

        return len(self.case_list)

    def __getitem__(self, idx):

        case_name = self.case_list[idx]

        return self.load_case(case_name)