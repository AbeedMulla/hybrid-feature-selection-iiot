"""Step 2: Describe the 10-second dataset and compare it with the 1-second dataset.

Counts records, duplicates and empty (all-zero) windows, and the highest
accuracy any classifier could reach. All records are used, but only for these
descriptive counts.

Outputs: results/audit_1s_vs_10s.csv
         results/audit_all_zero_by_category.csv
"""

import pandas as pd

from common import (
    PREPARED_10S,
    PREPARED_1S,
    RESULTS_DIR,
    all_zero_mask,
    conflict_ceiling,
    load_dataset,
)


def window_structure(df):
    """Window length and the time step between windows of the same run."""
    start = pd.to_datetime(df["timestamp_start"])
    if "timestamp_end" in df.columns:
        end = pd.to_datetime(df["timestamp_end"])
        length = "/".join(str(v) for v in sorted((end - start).dt.total_seconds().unique()))
    else:
        # The 1-second parquet has no timestamp_end; the length was checked on the raw file.
        length = "1.0 (verified on raw file)"

    keys = ["label_full", "device_name"]
    ordered = df.assign(start=start).sort_values(keys + ["start"])
    step = ordered.groupby(keys)["start"].diff().dt.total_seconds()
    is_attack = ordered["target"] == 1
    return {
        "window_length_s": length,
        "attack_step_s": "/".join(str(v) for v in sorted(step[is_attack].dropna().unique())),
        "benign_step_s": "/".join(str(v) for v in sorted(step[~is_attack].dropna().unique())),
    }


def audit(name, path):
    df, X, y = load_dataset(path)
    zero = all_zero_mask(X)
    duplicated = X.duplicated(keep="first")
    ceiling = conflict_ceiling(X, y)

    row = {
        "dataset": name,
        "observations": len(df),
        "benign": int((y == 0).sum()),
        "attack": int((y == 1).sum()),
        "attack_share": (y == 1).mean(),
        "numerical_features": X.shape[1],
        "missing_values": int(X.isna().sum().sum()),
        "infinite_values": int(X.isin([float("inf"), float("-inf")]).sum().sum()),
        "duplicate_rows_beyond_first": int(duplicated.sum()),
        "duplicate_benign_rows": int((duplicated & (y == 0)).sum()),
        "duplicate_attack_rows": int((duplicated & (y == 1)).sum()),
        "all_zero_benign": int((zero & (y == 0)).sum()),
        "all_zero_benign_share": (zero & (y == 0)).sum() / (y == 0).sum(),
        "all_zero_attack": int((zero & (y == 1)).sum()),
        "all_zero_attack_share": (zero & (y == 1)).sum() / (y == 1).sum(),
        "attack_scenarios": df.loc[y == 1, "label_full"].nunique(),
        "devices": df["device_name"].nunique(),
        **ceiling,
        **window_structure(df),
    }

    by_category = (
        pd.DataFrame({"label2": df["label2"], "all_zero": zero})
        .groupby("label2")["all_zero"]
        .agg(rows="size", all_zero="sum", all_zero_share="mean")
        .reset_index()
        .assign(dataset=name)
    )
    return row, by_category


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    rows, categories = [], []
    for name, path in [("1-second (r4)", PREPARED_1S), ("10-second (r5)", PREPARED_10S)]:
        row, by_category = audit(name, path)
        rows.append(row)
        categories.append(by_category)

    summary = pd.DataFrame(rows).set_index("dataset").T
    summary.to_csv(RESULTS_DIR / "audit_1s_vs_10s.csv")
    pd.concat(categories).to_csv(RESULTS_DIR / "audit_all_zero_by_category.csv", index=False)

    pd.set_option("display.width", 200)
    print(summary.to_string())
    print()
    print(pd.concat(categories).pivot(index="label2", columns="dataset", values="all_zero_share").round(4))


if __name__ == "__main__":
    main()
