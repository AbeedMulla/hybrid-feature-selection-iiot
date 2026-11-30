"""Step 3: Initial hybrid feature ranking on the 60% training split.

This ranking is used for the feature-overlap (Venn) and top-25 ranking figures.
The final 25 features are chosen later from the cross-validated rankings
(05_cv_feature_rankings.py and 08_final_holdout_evaluation.py).

Outputs: results/r4_combined_feature_rankings.csv
         results/r4_top_{8,10,15,16,20,25}_features.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from common import (
    FEATURE_COUNTS,
    RESULTS_DIR,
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


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading dataset...")
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    train_idx = load_splits()["train_idx"]
    X_train_raw = X.iloc[train_idx]
    y_train = y.iloc[train_idx].to_numpy()

    # Median imputation fitted on the training split only
    imputer = SimpleImputer(strategy="median")
    X_train = pd.DataFrame(imputer.fit_transform(X_train_raw), columns=X.columns)

    feature_names = X.columns
    n_features = len(feature_names)
    print("Training records:", len(X_train))
    print("Total numerical features:", n_features)

    print("\n1/3: XGBoost gain importance...")
    start = perf_counter()
    xgb_scores = xgboost_gain_scores(X_train, y_train, feature_names)
    print(f"Time: {perf_counter() - start:.2f} seconds")

    print("\n2/3: Mutual Information...")
    start = perf_counter()
    mi_scores = mutual_information_scores(X_train, y_train, feature_names)
    print(f"Time: {perf_counter() - start:.2f} seconds")

    print("\n3/3: Linear SVM RFE...")
    start = perf_counter()
    rfe_levels = svm_rfe_levels(X_train, y_train, feature_names)
    print(f"Time: {perf_counter() - start:.2f} seconds")

    ranking = combine_rankings(xgb_scores, mi_scores, rfe_levels)

    # Overlap between the three methods' top-20 lists
    xgb_top, mi_top, rfe_top = add_top_k_votes(ranking)
    common_features = xgb_top & mi_top & rfe_top
    majority_features = ranking.index[ranking["Top20 Votes"] >= 2]

    # Keep the raw method scores for reference
    ranking["XGB Gain"] = xgb_scores
    ranking["Mutual Information"] = mi_scores
    ranking["RFE Elimination Level"] = rfe_levels

    ranking = sort_by_consensus(ranking)
    ranking.insert(1, "Combined Position", np.arange(1, n_features + 1))
    ranking.to_csv(RESULTS_DIR / "r4_combined_feature_rankings.csv", index=False)

    for count in FEATURE_COUNTS:
        ranking.head(count)[["Feature"]].to_csv(
            RESULTS_DIR / f"r4_top_{count}_features.csv", index=False
        )

    print("\nTop-20 features common to all three methods:", len(common_features))
    print("Top-20 features selected by at least two methods:", len(majority_features))
    print("\nTop 25 features by consensus score:")
    print(
        ranking.head(25)[
            ["Combined Position", "Feature", "Consensus Score", "Top20 Votes"]
        ].to_string(index=False)
    )
    print("\nSaved results in", RESULTS_DIR)


if __name__ == "__main__":
    main()
