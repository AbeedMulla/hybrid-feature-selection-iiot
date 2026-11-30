"""Step 1: Prepare the 10-second dataset.

Uses the same steps as one_second/01_prepare_dataset.py: find the numerical
features (from the first 10,000 attack rows), combine the attack and benign
files, turn label1 into 0/1, replace infinite values with NaN and store the
features as float32. A few more metadata columns are kept for grouping and
error analysis. They are never used as features.

Input:  dataset/attack_data/attack_samples_10sec.csv
        dataset/benign_data/benign_samples_10sec.csv
Output: dataset/prepared_datasense_10sec.parquet
"""

import numpy as np
import pandas as pd

from common import DATASET_DIR, METADATA_COLUMNS, PREPARED_10S


def find_raw_file(folder, filename):
    """Find a raw CSV file anywhere inside the given dataset folder."""
    matches = sorted((DATASET_DIR / folder).rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside {DATASET_DIR / folder}.\n"
            "Download and extract the DataSense dataset as described in README.md."
        )
    return matches[0]


def main():
    attack_file = find_raw_file("attack_data", "attack_samples_10sec.csv")
    benign_file = find_raw_file("benign_data", "benign_samples_10sec.csv")

    sample = pd.read_csv(attack_file, nrows=10000)
    feature_columns = [
        column
        for column in sample.select_dtypes(include="number").columns
        if not column.lower().startswith("label")
    ]
    print("Numerical features:", len(feature_columns))

    columns = feature_columns + METADATA_COLUMNS
    attack = pd.read_csv(attack_file, usecols=columns)
    benign = pd.read_csv(benign_file, usecols=columns)
    df = pd.concat([attack, benign], ignore_index=True)

    df["target"] = df["label1"].map({"benign": 0, "attack": 1})
    if df["target"].isna().any():
        raise ValueError("Unexpected values in label1.")
    df["target"] = df["target"].astype(int)

    df[feature_columns] = df[feature_columns].replace([np.inf, -np.inf], np.nan)
    df[feature_columns] = df[feature_columns].astype("float32")

    # Features first, then metadata, then the target (as in one_second/)
    df = df[feature_columns + METADATA_COLUMNS + ["target"]]
    df.to_parquet(PREPARED_10S, index=False)

    print("Attack rows:", len(attack), "| Benign rows:", len(benign), "| Total:", len(df))
    print("Saved:", PREPARED_10S)


if __name__ == "__main__":
    main()
