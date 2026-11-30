"""Hybrid rank-based feature selection.

Three feature-ranking methods are combined with equal weights:

- Embedded: XGBoost gain-based feature importance
- Filter:   Mutual Information
- Wrapper:  Recursive Feature Elimination (RFE) with a Linear SVM

Each method's ranking is normalized to [0, 1] (rank 1 -> 1.0, last rank -> 0.0)
and the three normalized ranks are averaged into a consensus score.
"""

import pandas as pd
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from common import RANDOM_STATE, TOP_K

METHODS = ["XGB", "MI", "RFE"]


def xgboost_gain_scores(X_train, y_train, feature_names):
    """Embedded method: XGBoost gain importance (higher is better)."""
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        importance_type="gain",
        eval_metric="logloss",
        n_jobs=2,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return pd.Series(model.feature_importances_, index=feature_names)


def mutual_information_scores(X_train, y_train, feature_names):
    """Filter method: mutual information with the target (higher is better)."""
    scores = mutual_info_classif(
        X_train, y_train, discrete_features=False, random_state=RANDOM_STATE
    )
    return pd.Series(scores, index=feature_names)


def svm_rfe_levels(X_train, y_train, feature_names):
    """Wrapper method: Linear SVM RFE elimination level (1 = kept longest, lower is better).

    scikit-learn converts step=0.2 once into a fixed batch of int(0.2 * 71) = 14
    features, so every iteration removes 14 features
    (71 -> 57 -> 43 -> 29 -> 15 -> 1). Elimination levels range from 1 to 6:
    one feature at level 1 and 14 features at each of levels 2 to 6.
    """
    X_scaled = StandardScaler().fit_transform(X_train)

    rfe = RFE(
        estimator=LinearSVC(dual=False, max_iter=3000, random_state=RANDOM_STATE),
        n_features_to_select=1,
        step=0.2,
    )
    rfe.fit(X_scaled, y_train)
    return pd.Series(rfe.ranking_, index=feature_names)


def combine_rankings(xgb_scores, mi_scores, rfe_levels):
    """Equal-weight normalized rank aggregation.

    Returns a table indexed by feature with each method's rank, its normalized
    score and the final consensus score. Tied values share an average rank.
    """
    n_features = len(xgb_scores)
    ranking = pd.DataFrame(index=xgb_scores.index)

    ranking["XGB Rank"] = xgb_scores.rank(ascending=False, method="average")
    ranking["MI Rank"] = mi_scores.rank(ascending=False, method="average")
    ranking["RFE Rank"] = rfe_levels.rank(ascending=True, method="average")

    # Rank 1 -> 1.0 and rank n -> 0.0
    for method in METHODS:
        ranking[f"{method} Normalized"] = (
            n_features - ranking[f"{method} Rank"]
        ) / (n_features - 1)

    # Each method contributes one third of the consensus score.
    ranking["Consensus Score"] = ranking[
        [f"{method} Normalized" for method in METHODS]
    ].mean(axis=1)

    return ranking


def top_k_features(ranking, rank_column, k=TOP_K):
    """The k best features for one method (ties broken alphabetically)."""
    ordered = (
        ranking.rename_axis("Feature")
        .reset_index()
        .sort_values([rank_column, "Feature"], ascending=[True, True])
    )
    return set(ordered.head(k)["Feature"])


def add_top_k_votes(ranking):
    """Count how many of the three methods place each feature in their top k."""
    top_sets = [top_k_features(ranking, f"{method} Rank") for method in METHODS]

    ranking["Top20 Votes"] = [
        sum(feature in top_set for top_set in top_sets)
        for feature in ranking.index
    ]
    return top_sets


def sort_by_consensus(ranking):
    """Order features by consensus score (ties broken alphabetically)."""
    return (
        ranking.rename_axis("Feature")
        .reset_index()
        .sort_values(["Consensus Score", "Feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
