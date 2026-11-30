"""Step 10: Measure the execution time of each feature selection step.

The fold-level feature ranking from step 5 is repeated with a timer around
each step (median imputation, XGBoost, Mutual Information, Linear SVM RFE and
rank aggregation). Each new ranking is checked against the saved ranking from
step 5. Completed folds are skipped if the script is restarted.

Outputs: results/r4_feature_selection_timing_folds.csv
         results/r4_feature_selection_timing_summary.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

from common import (
    N_FOLDS,
    RANDOM_STATE,
    RESULTS_DIR,
    development_and_test_indices,
    features_and_target,
    load_prepared_dataset,
    load_splits,
)
from feature_ranking import (
    combine_rankings,
    mutual_information_scores,
    sort_by_consensus,
    svm_rfe_levels,
    xgboost_gain_scores,
)

RANKINGS_FILE = RESULTS_DIR / "r4_cv_fold_feature_rankings.csv"
FOLD_FILE = RESULTS_DIR / "r4_feature_selection_timing_folds.csv"
SUMMARY_FILE = RESULTS_DIR / "r4_feature_selection_timing_summary.csv"

OPERATIONS = {
    "Imputation_s": "Median Imputation",
    "XGBoost_s": "XGBoost",
    "Mutual_Information_s": "Mutual Information",
    "RFE_s": "RFE",
    "Rank_Aggregation_s": "Rank Aggregation",
    "Total_Feature_Selection_s": "Total Feature Selection",
}


def summarize(timings):
    """Mean, standard deviation and total time of each operation across folds."""
    rows = [
        {
            "Operation": name,
            "Mean_Time_s": timings[column].mean(),
            "Std_Time_s": timings[column].std(),
            "Total_Time_s": timings[column].sum(),
        }
        for column, name in OPERATIONS.items()
    ]
    return pd.DataFrame(rows)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading dataset...", flush=True)
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    development_idx, test_idx = development_and_test_indices(load_splits())
    X_dev = X.iloc[development_idx].reset_index(drop=True)
    y_dev = y.iloc[development_idx].reset_index(drop=True)

    feature_names = X_dev.columns
    if len(feature_names) != 71:
        raise ValueError(f"Expected 71 features, found {len(feature_names)}.")

    print(f"Development records: {len(X_dev):,}")
    print(f"Excluded test records: {len(test_idx):,}")
    print(f"Features: {len(feature_names)}")

    original_rankings = pd.read_csv(RANKINGS_FILE)

    # Skip folds that are already saved.
    timings = pd.read_csv(FOLD_FILE).to_dict("records") if FOLD_FILE.exists() else []
    completed = {int(row["Fold"]) for row in timings}

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for fold_no, (train_pos, _) in enumerate(cv.split(X_dev, y_dev), start=1):
        if fold_no in completed:
            print(f"Fold {fold_no}: already completed")
            continue

        print(f"\nFold {fold_no}/{N_FOLDS}", flush=True)
        X_fold = X_dev.iloc[train_pos]
        y_fold = y_dev.iloc[train_pos].to_numpy()

        start = perf_counter()
        X_train = SimpleImputer(strategy="median").fit_transform(X_fold)
        imputation_time = perf_counter() - start

        start = perf_counter()
        xgb_scores = xgboost_gain_scores(X_train, y_fold, feature_names)
        xgb_time = perf_counter() - start
        print(f"XGBoost: {xgb_time:.4f} s", flush=True)

        start = perf_counter()
        mi_scores = mutual_information_scores(X_train, y_fold, feature_names)
        mi_time = perf_counter() - start
        print(f"Mutual Information: {mi_time:.4f} s", flush=True)

        # RFE time includes standardization.
        start = perf_counter()
        rfe_levels = svm_rfe_levels(X_train, y_fold, feature_names)
        rfe_time = perf_counter() - start
        print(f"RFE: {rfe_time:.4f} s", flush=True)

        start = perf_counter()
        ranking = sort_by_consensus(combine_rankings(xgb_scores, mi_scores, rfe_levels))
        ranking_time = perf_counter() - start

        total_time = imputation_time + xgb_time + mi_time + rfe_time + ranking_time

        # The timed run must reproduce the saved ranking for this fold.
        original = original_rankings[original_rankings["Fold"] == fold_no].sort_values(
            "Combined Position"
        )
        matching = ranking["Feature"].tolist() == original["Feature"].tolist() and np.allclose(
            ranking["Consensus Score"], original["Consensus Score"], rtol=0, atol=1e-10
        )

        print(f"Original ranking matches: {matching}")
        print(f"Rank aggregation: {ranking_time:.4f} s")
        print(f"Total feature selection: {total_time:.4f} s")

        timings.append({
            "Fold": fold_no,
            "Training_Records": len(X_train),
            "Imputation_s": imputation_time,
            "XGBoost_s": xgb_time,
            "Mutual_Information_s": mi_time,
            "RFE_s": rfe_time,
            "Rank_Aggregation_s": ranking_time,
            "Total_Feature_Selection_s": total_time,
            "Ranking_Matches_Original": matching,
        })
        pd.DataFrame(timings).to_csv(FOLD_FILE, index=False)

    timing_df = pd.DataFrame(timings)
    summary = summarize(timing_df)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\nFeature selection timing:")
    print(summary.round(4).to_string(index=False))
    print(
        "\nFolds matching the saved rankings:",
        int(timing_df["Ranking_Matches_Original"].sum()), "/", N_FOLDS,
    )
    print("Saved:", SUMMARY_FILE)


if __name__ == "__main__":
    main()
