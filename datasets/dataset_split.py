from sklearn.model_selection import train_test_split


def create_dataset_split(
    case_list,
    test_size=0.2,
    val_size=0.1,
    random_seed=42
):

    train_cases, test_cases = train_test_split(
        case_list,
        test_size=test_size,
        random_state=random_seed
    )

    train_cases, val_cases = train_test_split(
        train_cases,
        test_size=val_size,
        random_state=random_seed
    )

    return (
        train_cases,
        val_cases,
        test_cases
    )