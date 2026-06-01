import os


def get_case_list(dataset_dir):

    cases = sorted(
        os.listdir(dataset_dir)
    )

    return cases


def verify_modalities(case_path):

    required_modalities = [
        "t1.nii.gz",
        "t1ce.nii.gz",
        "t2.nii.gz",
        "flair.nii.gz"
    ]

    for modality in required_modalities:

        modality_path = os.path.join(
            case_path,
            modality
        )

        if not os.path.exists(modality_path):

            return False

    return True