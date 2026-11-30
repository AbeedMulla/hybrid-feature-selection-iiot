"""Step 1: Combine the raw DataSense 1-second attack and benign files into one dataset.

Input:  dataset/attack_data/attack_samples_1sec.csv
        dataset/benign_data/benign_samples_1sec.csv
Output: dataset/prepared_datasense.parquet
"""

import numpy as np
import pandas as pd

from common import DATASET_DIR, PREPARED_DATASET

METADATA_COLUMNS = ["label1", "label2", "label_full", "device_name", "timestamp_start"]


def find_raw_file(folder, filename):
    """Find a raw CSV file anywhere inside the given dataset folder."""
    matches = sorted((DATASET_DIR / folder).rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside {DATASET_DIR / folder}.\n"
            "Download and extract the DataSense dataset as described in README.md."
        )
    return matches[0]


def load_csv(path, columns):
    """Read a large CSV file in chunks to limit memory use."""
    chunks = pd.read_csv(path, usecols=columns, chunksize=50000)
    return pd.concat(chunks, ignore_index=True)


def main():
    attack_path = find_raw_file("attack_data", "attack_samples_1sec.csv")
    benign_path = find_raw_file("benign_data", "benign_samples_1sec.csv")

    print("Preparing DataSense IIoT 2025 dataset...")

    # Candidate features are all numerical columns except the labels.
    sample = pd.read_csv(attack_path, nrows=10000)
    feature_columns = [
        column
        for column in sample.select_dtypes(include="number").columns
        if not column.lower().startswith("label")
    ]
    print("Numerical features:", len(feature_columns))

    columns_to_load = feature_columns + METADATA_COLUMNS

    print("\nLoading attack data...")
    attack = load_csv(attack_path, columns_to_load)
    print("Attack shape:", attack.shape)

    print("\nLoading benign data...")
    benign = load_csv(benign_path, columns_to_load)
    print("Benign shape:", benign.shape)

    df = pd.concat([attack, benign], ignore_index=True)
    print("\nCombined dataset shape:", df.shape)

    # Binary target: 0 = benign, 1 = attack
    df["target"] = df["label1"].map({"benign": 0, "attack": 1})
    if df["target"].isna().any():
        raise ValueError("Unexpected values found in the label1 column.")
    df["target"] = df["target"].astype(int)

    # Infinite values are treated as missing (later filled by median imputation).
    df[feature_columns] = df[feature_columns].replace([np.inf, -np.inf], np.nan)
    print("\nMissing numerical values:", df[feature_columns].isna().sum().sum())

    print("\nClass distribution:")
    print(df["target"].value_counts())
    print("\nAttack categories:")
    print(df["label2"].value_counts())
    print("\nNumber of scenarios:", df["label_full"].nunique())

    # float32 halves memory use.
    df[feature_columns] = df[feature_columns].astype("float32")
    df.to_parquet(PREPARED_DATASET, index=False)

    print("\nTotal records:", len(df))
    print("Candidate features:", len(feature_columns))
    print("Saved:", PREPARED_DATASET)


if __name__ == "__main__":
    main()
