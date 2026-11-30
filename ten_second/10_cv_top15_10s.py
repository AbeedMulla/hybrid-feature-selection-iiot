"""Step 10: Add the hybrid top-15 feature set (development data only).

This feature set was added after step 8 had been run.
- Reuses the saved fold rankings from step 7; nothing is ranked again.
- Tests Random Forest and LightGBM with each fold's own top 15 features on the
  grouped and session folds, in the same way as step 8.
- Adds the new rows to the step 8 output files. The earlier files are first
  copied to results/pre_top15_backup/, and the script checks that none of the
  earlier values changed.
- Also collects the one-second top-15 CV results from one_second/results/
  (nothing is rerun).

Outputs: updated fs10_subset_folds/summary/paired_vs71/pooled/dev_ceilings/stability/
         selection_frequency/final_consensus CSVs, results/fs10_final_15_features.csv,
         results/fs10_oof_predictions_top15.csv.gz, results/r4_1s_reference_cv.csv
"""

import importlib
import shutil
from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score

from common import (
    ONE_SECOND_RESULTS,
    PREPARED_10S,
    PREPARED_1S,
    RESULTS_DIR,
    SPLITS_1S_DEV,
    SPLITS_10S,
    SPLITS_SESSION,
    all_metrics,
    conflict_ceiling,
    create_pipeline,
    load_dataset,
)

# Reuse the functions from step 8. Python cannot import a file whose name starts
# with a digit using a normal import statement, so importlib is used instead.
step8 = importlib.import_module("08_cv_feature_subsets_10s")

NEW_CONFIG = "Hybrid top-15"
K = 15
CONFIG_ORDER = ["All 71", "Hybrid top-25", "Hybrid top-17", "Hybrid top-15", "Hybrid top-12",
                "Paper 13 (partial)"]
BACKUP_DIR = RESULTS_DIR / "pre_top15_backup"
UPDATED_FILES = ["fs10_subset_folds.csv", "fs10_subset_summary.csv", "fs10_subset_paired_vs71.csv",
                 "fs10_subset_pooled.csv", "fs10_dev_ceilings.csv", "fs10_stability.csv",
                 "fs10_selection_frequency.csv", "fs10_final_consensus.csv"]


def backup():
    BACKUP_DIR.mkdir(exist_ok=True)
    for name in UPDATED_FILES:
        target = BACKUP_DIR / name
        if not target.exists():          # never overwrite the original backup
            shutil.copy2(RESULTS_DIR / name, target)


def evaluate_top15(X_dev, y_dev, dev_idx, schemes, rankings):
    rows, predictions = [], []
    for scheme, folds in schemes.items():
        for k in range(1, folds.max() + 1):
            val = folds == k
            train = ~val
            fold_ranking = rankings[(rankings["Scheme"] == scheme) & (rankings["Fold"] == k)]
            cols = step8.features_for(NEW_CONFIG, fold_ranking, X_dev.columns)
            X_train, X_val = X_dev.loc[train, cols], X_dev.loc[val, cols]
            y_train, y_val = y_dev[train].to_numpy(), y_dev[val].to_numpy()
            floor = step8.unavoidable_errors(X_val, y_dev[val])

            for model_name in step8.MODELS:
                pipeline = create_pipeline(model_name)
                start = perf_counter()
                pipeline.fit(X_train, y_train)
                fit_time = perf_counter() - start

                start = perf_counter()
                y_pred = pipeline.predict(X_val)
                predict_time = perf_counter() - start
                y_score = pipeline.predict_proba(X_val)[:, 1]

                metrics = all_metrics(y_val, y_pred, y_score)
                errors = metrics["FP"] + metrics["FN"]
                rows.append({
                    "Scheme": scheme, "Fold": k, "Config": NEW_CONFIG, "Model": model_name,
                    "Features": len(cols), **metrics,
                    "Precision (weighted)": precision_score(y_val, y_pred, average="weighted"),
                    "Training Time (s)": fit_time, "Prediction Time (s)": predict_time,
                    "Errors": errors, "Unavoidable Errors": floor, "Reducible Errors": errors - floor,
                    "Fold Accuracy Ceiling": 1 - floor / len(y_val),
                })
                predictions.append(pd.DataFrame({
                    "row_id": dev_idx[val], "scheme": scheme, "fold": k, "config": NEW_CONFIG,
                    "model": model_name, "y_true": y_val, "y_pred": y_pred, "p_attack": y_score}))
            print(f"{scheme} fold {k} done", flush=True)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def check_unchanged(name, new, keys):
    """Check that every row of the backed-up file is unchanged in the new table."""
    old = pd.read_csv(BACKUP_DIR / name)
    merged = old.merge(new, on=keys, how="left", suffixes=("_old", "_new"), indicator=True)
    assert (merged["_merge"] == "both").all(), f"{name}: earlier rows missing"
    for column in old.columns:
        if column in keys:
            continue
        a, b = merged[f"{column}_old"], merged[f"{column}_new"]
        same = (a == b) | (a.isna() & b.isna())
        assert same.all(), f"{name}: column {column} changed"
    print(f"{name}: all {len(old)} earlier rows unchanged")


def order(df):
    df = df.copy()
    df["_order"] = df["Config"].map(CONFIG_ORDER.index)
    sort = [c for c in ["Scheme", "Fold", "_order", "Model"] if c in df.columns]
    return df.sort_values(sort, kind="stable").drop(columns="_order").reset_index(drop=True)


def stability_rows(rankings):
    rows = []
    for scheme, part in rankings.groupby("Scheme", sort=False):
        sets = [set(r.head(K)["Feature"]) for _, r in part.groupby("Fold")]
        jaccard = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
        rows.append({"Scheme": scheme, "k": K, "mean_pairwise_jaccard": np.mean(jaccard),
                     "min_pairwise_jaccard": np.min(jaccard),
                     "features_in_all_folds": len(set.intersection(*sets)),
                     "distinct_features_used": len(set.union(*sets))})
    return pd.DataFrame(rows)


def r4_reference():
    """One-second CV results (row-level folds), read from one_second/results/.

    Weighted and macro F1 are calculated exactly from each fold's precision,
    recall and class counts. The one-second folds are recreated in
    splits_1sec_dev.npz.
    """
    subsets = pd.read_csv(ONE_SECOND_RESULTS / "r4_cv_feature_subsets_folds.csv")
    full = pd.read_csv(ONE_SECOND_RESULTS / "r4_cv_71_fold_results.csv")
    folds = pd.concat([full, subsets], ignore_index=True)
    folds = folds[folds["Model"].isin(["LightGBM", "Random Forest"]) & folds["Features"].isin([71, 25, 15])]

    split = np.load(SPLITS_1S_DEV, allow_pickle=True)
    _, _, y1 = load_dataset(PREPARED_1S)
    y_dev = y1.to_numpy()[split["dev_idx"]]
    fold_of = split["dev_fold_row_level"]
    n1 = {k: int((y_dev[fold_of == k] == 1).sum()) for k in range(1, 11)}
    n0 = {k: int((y_dev[fold_of == k] == 0).sum()) for k in range(1, 11)}

    def derived(row):
        k = int(row["Fold"])
        tp = row["Recall"] * n1[k]
        fp = tp / row["Precision"] - tp
        tn, fn = n0[k] - fp, n1[k] - tp
        f1_benign = 2 * tn / (2 * tn + fn + fp)
        f1_attack = row["F1 Score"]
        weighted = (f1_benign * n0[k] + f1_attack * n1[k]) / (n0[k] + n1[k])
        return pd.Series({"F1 (weighted)": weighted, "F1 (macro)": (f1_benign + f1_attack) / 2})

    folds = pd.concat([folds.reset_index(drop=True), folds.reset_index(drop=True).apply(derived, axis=1)], axis=1)
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "F1 (weighted)", "F1 (macro)", "ROC-AUC",
               "Training Time (s)", "Prediction Time (s)"]
    summary = folds.groupby(["Features", "Model"])[metrics].agg(["mean", "std"])
    summary.columns = [f"{m} {s}" for m, s in summary.columns]
    summary = summary.reset_index().sort_values(["Features", "Model"], ascending=[False, True])
    summary.insert(0, "Source", "r4, 1-s windows, row-level 10-fold CV on r4 development set")
    return summary


def main():
    backup()
    df, X, y = load_dataset(PREPARED_10S)
    splits = np.load(SPLITS_10S, allow_pickle=True)
    dev_idx = splits["dev_idx"]
    X_dev = X.iloc[dev_idx].reset_index(drop=True)
    y_dev = pd.Series(y.to_numpy()[dev_idx])
    schemes = {"grouped": splits["dev_fold_grouped"],
               "session": np.load(SPLITS_SESSION)["dev_fold_session"]}
    rankings = pd.read_csv(RESULTS_DIR / "fs10_fold_rankings.csv")

    old_folds = pd.read_csv(BACKUP_DIR / "fs10_subset_folds.csv")
    assert NEW_CONFIG not in set(old_folds["Config"]), "top-15 already in the backup"
    new_folds, predictions = evaluate_top15(X_dev, y_dev, dev_idx, schemes, rankings)
    predictions.to_csv(RESULTS_DIR / "fs10_oof_predictions_top15.csv.gz", index=False)

    folds_df = order(pd.concat([old_folds, new_folds], ignore_index=True))
    folds_df.to_csv(RESULTS_DIR / "fs10_subset_folds.csv", index=False)
    check_unchanged("fs10_subset_folds.csv", pd.read_csv(RESULTS_DIR / "fs10_subset_folds.csv"),
                    ["Scheme", "Fold", "Config", "Model"])

    keys = ["Scheme", "Config", "Model"]
    summary = folds_df.groupby(keys, sort=False)[step8.METRICS + ["Features"]].agg(["mean", "std"])
    summary.columns = [f"{m} {s}" for m, s in summary.columns]
    summary = order(summary.reset_index())
    summary.to_csv(RESULTS_DIR / "fs10_subset_summary.csv", index=False)
    check_unchanged("fs10_subset_summary.csv", pd.read_csv(RESULTS_DIR / "fs10_subset_summary.csv"), keys)

    paired = order(step8.paired_vs_71(folds_df))
    paired.to_csv(RESULTS_DIR / "fs10_subset_paired_vs71.csv", index=False)
    check_unchanged("fs10_subset_paired_vs71.csv", pd.read_csv(RESULTS_DIR / "fs10_subset_paired_vs71.csv"),
                    keys + ["Metric"])

    pooled = folds_df.groupby(keys, sort=False)[["TN", "FP", "FN", "TP", "Errors", "Unavoidable Errors",
                                                 "Reducible Errors"]].sum().reset_index()
    pooled["Pooled Accuracy"] = 1 - pooled["Errors"] / len(dev_idx)
    pooled["Pooled Accuracy Ceiling"] = 1 - pooled["Unavoidable Errors"] / len(dev_idx)
    pooled = order(pooled)
    pooled.to_csv(RESULTS_DIR / "fs10_subset_pooled.csv", index=False)
    check_unchanged("fs10_subset_pooled.csv", pd.read_csv(RESULTS_DIR / "fs10_subset_pooled.csv"), keys)

    # Stability, final consensus and selection frequency for k = 15
    grouped = rankings[rankings["Scheme"] == "grouped"]
    stability = pd.concat([pd.read_csv(BACKUP_DIR / "fs10_stability.csv"), stability_rows(rankings)])
    stability = stability.sort_values(["Scheme", "k"], ascending=[True, False], kind="stable")
    stability.to_csv(RESULTS_DIR / "fs10_stability.csv", index=False)
    check_unchanged("fs10_stability.csv", pd.read_csv(RESULTS_DIR / "fs10_stability.csv"), ["Scheme", "k"])

    final = pd.read_csv(BACKUP_DIR / "fs10_final_consensus.csv")
    top15_counts = grouped.groupby("Feature")["Combined Position"].apply(lambda p: int((p <= K).sum()))
    final.insert(final.columns.get_loc("Folds_in_Top12"), "Folds_in_Top15", final["Feature"].map(top15_counts))
    final.to_csv(RESULTS_DIR / "fs10_final_consensus.csv", index=False)
    check_unchanged("fs10_final_consensus.csv", pd.read_csv(RESULTS_DIR / "fs10_final_consensus.csv"), ["Feature"])
    final.head(K)[["Feature"]].to_csv(RESULTS_DIR / "fs10_final_15_features.csv", index=False)

    frequency = pd.read_csv(BACKUP_DIR / "fs10_selection_frequency.csv")
    frequency.insert(frequency.columns.get_loc("in_top12"), "in_top15", frequency["Feature"].map(top15_counts))
    frequency.to_csv(RESULTS_DIR / "fs10_selection_frequency.csv", index=False)
    check_unchanged("fs10_selection_frequency.csv", pd.read_csv(RESULTS_DIR / "fs10_selection_frequency.csv"),
                    ["Feature"])

    ceilings = pd.read_csv(BACKUP_DIR / "fs10_dev_ceilings.csv")
    final15 = final.head(K)["Feature"].tolist()
    ceilings = pd.concat([ceilings, pd.DataFrame([{
        "Partition": "10-s development (all rows)", "Features": "Final consensus top-15",
        **conflict_ceiling(X_dev[final15], y_dev)}])], ignore_index=True)
    ceilings.to_csv(RESULTS_DIR / "fs10_dev_ceilings.csv", index=False)
    check_unchanged("fs10_dev_ceilings.csv", pd.read_csv(RESULTS_DIR / "fs10_dev_ceilings.csv"),
                    ["Partition", "Features"])

    r4_reference().to_csv(RESULTS_DIR / "r4_1s_reference_cv.csv", index=False)
    print("Done.")


if __name__ == "__main__":
    main()
