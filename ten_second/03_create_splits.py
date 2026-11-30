"""Step 3: Create the grouped holdout and cross-validation folds.

Records from the same group always stay in the same partition:
- Attack records: one group per attack scenario (label_full). The 10-second
  windows of a scenario overlap by 5 seconds.
- Benign records: one group per 2-minute block of the benign capture. A block
  covers all devices.

Partitions, stratified by attack category (label2):
- 10-second holdout: one fold of StratifiedGroupKFold(5), about 20% of the
  records. It is only used after the final configurations are frozen.
- 10-second development folds: StratifiedGroupKFold(10) on the other records.
- 10-second row-level folds: StratifiedKFold(10) on the same records. These are
  only a secondary benchmark, because overlapping windows from one attack can
  end up in both training and validation folds.
- 1-second grouped folds: the same grouping applied to the one-second
  development records (the one-second test set is not used), so the two window
  sizes can be compared with the same kind of split. The one-second row-level
  folds are saved too.

Outputs: results/splits_10sec.npz, results/splits_1sec_dev.npz,
         results/split_summary.csv, results/split_leakage_checks.csv
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from common import (
    N_FOLDS,
    PREPARED_10S,
    PREPARED_1S,
    RANDOM_STATE,
    RESULTS_DIR,
    SPLITS_1S,
    SPLITS_1S_DEV,
    SPLITS_10S,
    load_dataset,
)

BENIGN_BLOCK_SECONDS = 120


def make_groups(df):
    """Attack scenario name, or 'benign_block_<k>' for 2-minute benign blocks."""
    start = pd.to_datetime(df["timestamp_start"])
    benign = df["target"] == 0
    block = ((start - start[benign].min()).dt.total_seconds() // BENIGN_BLOCK_SECONDS).astype(int)
    return np.where(benign, "benign_block_" + block.astype(str), df["label_full"])


def window_intervals(df, window_seconds):
    start = pd.to_datetime(df["timestamp_start"])
    if "timestamp_end" in df.columns:
        end = pd.to_datetime(df["timestamp_end"])
    else:
        end = start + pd.Timedelta(seconds=window_seconds)
    return start.to_numpy(), end.to_numpy()


def overlapping_rows(df, starts, ends, idx_a, idx_b):
    """Count rows of idx_b whose time window overlaps a window of idx_a on the same device."""
    count = 0
    devices = df["device_name"].to_numpy()
    for device in np.unique(devices[idx_b]):
        a = idx_a[devices[idx_a] == device]
        b = idx_b[devices[idx_b] == device]
        if len(a) == 0:
            continue
        order = np.argsort(starts[a])
        a_start, a_end = starts[a][order], ends[a][order]
        max_end = np.maximum.accumulate(a_end)
        # last window in idx_a that starts before each idx_b window ends
        pos = np.searchsorted(a_start, ends[b], side="left") - 1
        has_earlier = pos >= 0
        count += int((max_end[pos[has_earlier]] > starts[b][has_earlier]).sum())
    return count


def summarize(df, groups, idx, partition):
    part = df.iloc[idx]
    is_benign = part["target"].to_numpy() == 0
    counts = part["label2"].value_counts()
    return {
        "partition": partition,
        "rows": len(idx),
        "benign": int(is_benign.sum()),
        "attack": int((~is_benign).sum()),
        "attack_share": 1 - is_benign.mean(),
        "attack_scenarios": len(set(groups[idx][~is_benign])),
        "benign_blocks": len(set(groups[idx][is_benign])),
        **{f"rows_{k}": int(v) for k, v in counts.items()},
    }


def leakage_checks(df, groups, starts, ends, name, folds):
    """Shared groups and overlapping time windows between training and evaluation rows."""
    rows = []
    for fold_name, train_idx, eval_idx in folds:
        rows.append({
            "dataset": name,
            "split": fold_name,
            "shared_groups": len(set(groups[train_idx]) & set(groups[eval_idx])),
            "eval_rows_overlapping_a_train_window": overlapping_rows(df, starts, ends, train_idx, eval_idx),
            "eval_rows": len(eval_idx),
        })
    return rows


def grouped_folds(y_strat, groups, n_splits):
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold = np.zeros(len(y_strat), dtype=int)
    for k, (_, val) in enumerate(cv.split(np.zeros(len(y_strat)), y_strat, groups), start=1):
        fold[val] = k
    return fold


def row_level_folds(y, n_splits):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold = np.zeros(len(y), dtype=int)
    for k, (_, val) in enumerate(cv.split(np.zeros(len(y)), y), start=1):
        fold[val] = k
    return fold


def fold_pairs(fold, prefix, base_idx=None):
    base_idx = np.arange(len(fold)) if base_idx is None else base_idx
    return [
        (f"{prefix} fold {k}", base_idx[fold != k], base_idx[fold == k])
        for k in range(1, fold.max() + 1)
    ]


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    summary_rows, check_rows = [], []

    # 10-second data
    df, X, y = load_dataset(PREPARED_10S)
    groups = make_groups(df)
    strat = df["label2"].to_numpy()
    starts, ends = window_intervals(df, 10)

    holdout_fold = grouped_folds(strat, groups, n_splits=5)
    test_idx = np.flatnonzero(holdout_fold == 1)
    dev_idx = np.flatnonzero(holdout_fold != 1)

    dev_grouped = grouped_folds(strat[dev_idx], groups[dev_idx], N_FOLDS)
    dev_row_level = row_level_folds(y.to_numpy()[dev_idx], N_FOLDS)

    np.savez(
        SPLITS_10S,
        dev_idx=dev_idx,
        test_idx=test_idx,
        dev_fold_grouped=dev_grouped,
        dev_fold_row_level=dev_row_level,
        groups=groups,
    )

    summary_rows += [summarize(df, groups, dev_idx, "10s development"), summarize(df, groups, test_idx, "10s holdout")]
    for k in range(1, N_FOLDS + 1):
        summary_rows.append(summarize(df, groups, dev_idx[dev_grouped == k], f"10s grouped fold {k}"))

    check_rows += leakage_checks(df, groups, starts, ends, "10s", [("holdout vs development", dev_idx, test_idx)])
    check_rows += leakage_checks(df, groups, starts, ends, "10s", fold_pairs(dev_grouped, "grouped", dev_idx))
    check_rows += leakage_checks(df, groups, starts, ends, "10s", fold_pairs(dev_row_level, "row-level", dev_idx))

    # Holdout rows whose exact feature vector also appears in the development data
    keys = pd.util.hash_pandas_object(X, index=False).to_numpy()
    shared = np.isin(keys[test_idx], keys[dev_idx])
    print(f"10s holdout rows whose feature vector also occurs in development: {shared.sum()} "
          f"({shared.mean():.2%}); all-zero among them: "
          f"{int((X.iloc[test_idx][shared] == 0).all(axis=1).sum())}")

    # 1-second data (development records only)
    df1, X1, y1 = load_dataset(PREPARED_1S)
    r4 = np.load(SPLITS_1S)
    dev1 = np.concatenate([r4["train_idx"], r4["val_idx"]])     # same order as one_second/
    groups1 = make_groups(df1)
    strat1 = df1["label2"].to_numpy()
    starts1, ends1 = window_intervals(df1, 1)

    dev1_grouped = grouped_folds(strat1[dev1], groups1[dev1], N_FOLDS)
    dev1_row_level = row_level_folds(y1.to_numpy()[dev1], N_FOLDS)   # same folds as one_second/
    np.savez(SPLITS_1S_DEV, dev_idx=dev1, dev_fold_grouped=dev1_grouped,
             dev_fold_row_level=dev1_row_level, groups=groups1)

    summary_rows.append(summarize(df1, groups1, dev1, "1s development (r4)"))
    check_rows += leakage_checks(df1, groups1, starts1, ends1, "1s", fold_pairs(dev1_grouped, "grouped", dev1))
    check_rows += leakage_checks(df1, groups1, starts1, ends1, "1s", fold_pairs(dev1_row_level, "row-level", dev1))

    summary = pd.DataFrame(summary_rows).fillna(0)
    summary.to_csv(RESULTS_DIR / "split_summary.csv", index=False)
    checks = pd.DataFrame(check_rows)
    checks.to_csv(RESULTS_DIR / "split_leakage_checks.csv", index=False)

    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print()
    print(checks.groupby(["dataset", checks["split"].str.split(" fold").str[0]])[
        ["shared_groups", "eval_rows_overlapping_a_train_window", "eval_rows"]].sum())


if __name__ == "__main__":
    main()
