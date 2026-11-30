"""Step 5: Hybrid feature ranking inside each of the ten cross-validation folds.

Feature selection uses only the training part of each fold, so the validation
part never influences which features are chosen. The script also measures how
stable the top-25 features are across the ten folds.

Completed folds are skipped if the script is restarted.

Outputs: results/r4_cv_fold_feature_rankings.csv
         results/r4_cv_top25_stability.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold

from common import (
    N_FOLDS,
    N_SELECTED,
    RANDOM_STATE,
    RESULTS_DIR,
    development_and_test_indices,
    features_and_target,
    load_prepared_dataset,
    load_splits,
)
from feature_ranking import (
    add_top_k_votes,
    combine_rankings,
    mutual_information_scores,
    sort_by_consensus,
    svm_rfe_levels,
    xgboost_gain_scores,
)

RANKINGS_FILE = RESULTS_DIR / "r4_cv_fold_feature_rankings.csv"
STABILITY_FILE = RESULTS_DIR / "r4_cv_top25_stability.csv"


def rank_features_for_fold(X_fold, y_fold, feature_names):
    """Run the three ranking methods on one training fold and combine them."""
    X_train = SimpleImputer(strategy="median").fit_transform(X_fold)

    xgb_scores = xgboost_gain_scores(X_train, y_fold, feature_names)
    print("  XGBoost finished", flush=True)

    mi_scores = mutual_information_scores(X_train, y_fold, feature_names)
    print("  Mutual Information finished", flush=True)

    rfe_levels = svm_rfe_levels(X_train, y_fold, feature_names)
    print("  RFE finished", flush=True)

    ranking = combine_rankings(xgb_scores, mi_scores, rfe_levels)
    add_top_k_votes(ranking)
    return sort_by_consensus(ranking)


def top25_stability(rankings):
    """How often each feature appears in a fold's top 25, and its average position."""
    top25 = rankings.loc[rankings["Combined Position"] <= N_SELECTED]

    return (
        top25.groupby("Feature")
        .agg(
            Folds_in_Top25=("Fold", "nunique"),
            Average_Position_When_Selected=("Combined Position", "mean"),
        )
        .sort_values(
            ["Folds_in_Top25", "Average_Position_When_Selected"],
            ascending=[False, True],
        )
        .reset_index()
    )


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading dataset and saved split...", flush=True)
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    development_idx, test_idx = development_and_test_indices(load_splits())
    X_dev = X.iloc[development_idx].reset_index(drop=True)
    y_dev = y.iloc[development_idx].reset_index(drop=True)

    feature_names = X_dev.columns
    n_features = len(feature_names)
    print(f"Development: {len(X_dev):,} rows | Test excluded: {len(test_idx):,} rows")
    print(f"Candidate features: {n_features}", flush=True)

    # Reuse folds that are already saved.
    rankings = pd.read_csv(RANKINGS_FILE) if RANKINGS_FILE.exists() else pd.DataFrame()

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for fold_no, (train_pos, _) in enumerate(cv.split(X_dev, y_dev), start=1):
        if not rankings.empty and "Fold" in rankings.columns:
            saved = rankings.loc[rankings["Fold"] == fold_no]
            if len(saved) == n_features and set(saved["Feature"]) == set(feature_names):
                print(f"Fold {fold_no}/{N_FOLDS}: already saved, skipping", flush=True)
                continue

        print(f"\nFold {fold_no}/{N_FOLDS}: ranking features on the training fold", flush=True)
        started = perf_counter()

        X_fold = X_dev.iloc[train_pos]
        y_fold = y_dev.iloc[train_pos].to_numpy()

        fold_ranking = rank_features_for_fold(X_fold, y_fold, feature_names)
        fold_ranking.insert(0, "Fold", fold_no)
        fold_ranking.insert(1, "Combined Position", np.arange(1, n_features + 1))

        # Replace any incomplete copy of this fold, then save.
        if rankings.empty:
            rankings = fold_ranking.copy()
        else:
            rankings = pd.concat(
                [rankings.loc[rankings["Fold"] != fold_no], fold_ranking],
                ignore_index=True,
            )
        rankings.sort_values(["Fold", "Combined Position"]).to_csv(RANKINGS_FILE, index=False)

        print("  Top 3:", ", ".join(fold_ranking.head(3)["Feature"]))
        print(f"  Saved | {perf_counter() - started:.1f} seconds", flush=True)

    stability = top25_stability(rankings)
    stability.to_csv(STABILITY_FILE, index=False)

    print("\nMost stable features (top 10):")
    print(stability.head(10).to_string(index=False))
    print("\nSaved:", RANKINGS_FILE)
    print("Saved:", STABILITY_FILE)


if __name__ == "__main__":
    main()
