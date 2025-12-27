import pandas as pd
from sklearn.model_selection import train_test_split


def make_patient_wise_splits(
    input_csv: str,
    output_dir: str,
    patient_column: str = "patient_id",
    label_column: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
):
    df = pd.read_csv(input_csv)

    patients = df[patient_column].unique()

    train_patients, test_patients = train_test_split(
        patients, test_size=test_size, random_state=seed
    )

    train_patients, val_patients = train_test_split(
        train_patients,
        test_size=val_size / (1 - test_size),
        random_state=seed,
    )

    train_df = df[df[patient_column].isin(train_patients)]
    val_df = df[df[patient_column].isin(val_patients)]
    test_df = df[df[patient_column].isin(test_patients)]

    train_df.to_csv(f"{output_dir}/train.csv", index=False)
    val_df.to_csv(f"{output_dir}/val.csv", index=False)
    test_df.to_csv(f"{output_dir}/test.csv", index=False)
