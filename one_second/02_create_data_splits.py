"""Step 2: Create the stratified 60/20/20 train, validation and test split.

The thesis combines train + validation (80%) into the development set used for
ten-fold cross-validation, and keeps the 20% test set for the final holdout test.

The split used in the thesis is included as results/data_splits.npz. If that file
already exists, this script only checks that it can be reproduced and does not
overwrite it.

Output: results/data_splits.npz
"""

import numpy as np
from sklearn.model_selection import train_test_split

from common import RANDOM_STATE, SPLITS_FILE, load_prepared_dataset


def create_splits(y):
    indices = np.arange(len(y))

    # 80% development, 20% test
    train_valid_idx, test_idx = train_test_split(
        indices, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Split the 80% into 60% training and 20% validation
    train_idx, val_idx = train_test_split(
        train_valid_idx,
        test_size=0.25,
        stratify=y.iloc[train_valid_idx],
        random_state=RANDOM_STATE,
    )

    return {"train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx}


def main():
    df = load_prepared_dataset()
    y = df["target"]
    print("Total records:", len(df))

    splits = create_splits(y)

    for name, idx in splits.items():
        print(f"{name}: {len(idx)} records, {int(y.iloc[idx].sum())} attacks")

    if SPLITS_FILE.exists():
        saved = np.load(SPLITS_FILE)
        matches = all(np.array_equal(saved[name], idx) for name, idx in splits.items())
        print("\nExisting split file:", SPLITS_FILE)
        print("Regenerated split matches saved split:", matches)
        if not matches:
            raise ValueError(
                "The regenerated split differs from the saved split. "
                "Check the dataset version and package versions."
            )
        return

    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SPLITS_FILE, **splits)
    print("\nSaved:", SPLITS_FILE)


if __name__ == "__main__":
    main()
