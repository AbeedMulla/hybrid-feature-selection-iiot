"""Step 7: Hybrid feature ranking inside each 10-second training fold.

Uses the same method as the one-second experiments (feature_ranking.py).
Median imputation and the three ranking methods are fitted on the training fold
only, and holdout records are never used.

Two kinds of folds:
- grouped: the main scenario-level folds (splits_10sec.npz)
- session: the robustness check from step 6, saved in splits_10sec_session.npz

Outputs: results/fs10_fold_rankings.csv, results/fs10_ranking_times.csv,
         results/fs10_stability.csv, results/fs10_selection_frequency.csv,
         results/fs10_final_consensus.csv, results/fs10_final_{25,17,12}_features.csv
"""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold

from common import (
    N_FOLDS,
    PREPARED_10S,
    RANDOM_STATE,
    RESULTS_DIR,
    SPLITS_10S,
    SPLITS_SESSION,
    load_dataset,
)
from feature_ranking import (
    add_top_k_votes,
    combine_rankings,
    mutual_information_scores,
    sort_by_consensus,
    svm_rfe_levels,
    xgboost_gain_scores,
)

SUBSET_SIZES = [25, 17, 12]


def session_folds(df, splits):
    """Session folds, built the same way as in 06_split_sensitivity.py."""
    dev_idx = splits["dev_idx"]
    date = pd.to_datetime(df["timestamp_start"]).dt.date.astype(str)
    session = np.where(df["target"] == 1, df["label2"] + "_" + date, splits["groups"])
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold = np.zeros(len(dev_idx), dtype=int)
    for k, (_, val) in enumerate(
        cv.split(np.zeros(len(dev_idx)), df["label2"].to_numpy()[dev_idx], session[dev_idx]), start=1
    ):
        fold[val] = k
    np.savez(SPLITS_SESSION, dev_fold_session=fold, session_groups=session)
    return fold


def rank_fold(X_train_raw, y_train, feature_names):
    times = {}
    start = perf_counter()
    X_train = SimpleImputer(strategy="median").fit_transform(X_train_raw)
    times["Imputation_s"] = perf_counter() - start

    start = perf_counter()
    xgb = xgboost_gain_scores(X_train, y_train, feature_names)
    times["XGBoost_s"] = perf_counter() - start

    start = perf_counter()
    mi = mutual_information_scores(X_train, y_train, feature_names)
    times["Mutual_Information_s"] = perf_counter() - start

    start = perf_counter()
    rfe = svm_rfe_levels(X_train, y_train, feature_names)
    times["RFE_s"] = perf_counter() - start

    start = perf_counter()
    ranking = combine_rankings(xgb, mi, rfe)
    add_top_k_votes(ranking)
    ranking = sort_by_consensus(ranking)
    times["Rank_Aggregation_s"] = perf_counter() - start
    return ranking, times


def stability(rankings, scheme):
    """Jaccard similarity between the fold top-k lists, and features kept in every fold."""
    rows = []
    for k in SUBSET_SIZES:
        sets = [set(r.head(k)["Feature"]) for _, r in rankings.groupby("Fold")]
        jaccard = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
        rows.append({
            "Scheme": scheme, "k": k,
            "mean_pairwise_jaccard": np.mean(jaccard), "min_pairwise_jaccard": np.min(jaccard),
            "features_in_all_folds": len(set.intersection(*sets)),
            "distinct_features_used": len(set.union(*sets)),
        })
    return rows


def main():
    df, X, y = load_dataset(PREPARED_10S)
    splits = np.load(SPLITS_10S, allow_pickle=True)
    dev_idx = splits["dev_idx"]
    X_dev = X.iloc[dev_idx].reset_index(drop=True)
    y_dev = y.to_numpy()[dev_idx]
    feature_names = X_dev.columns

    schemes = {"grouped": splits["dev_fold_grouped"], "session": session_folds(df, splits)}

    all_rankings, all_times, stability_rows = [], [], []
    for scheme, folds in schemes.items():
        scheme_rankings = []
        for k in range(1, N_FOLDS + 1):
            train = folds != k
            ranking, times = rank_fold(X_dev[train], y_dev[train], feature_names)
            ranking.insert(0, "Scheme", scheme)
            ranking.insert(1, "Fold", k)
            ranking.insert(2, "Combined Position", np.arange(1, len(ranking) + 1))
            scheme_rankings.append(ranking)
            all_times.append({"Scheme": scheme, "Fold": k, "Training_Records": int(train.sum()), **times,
                              "Total_Feature_Selection_s": sum(times.values())})
            print(f"{scheme} fold {k:2d}: total {sum(times.values()):.1f}s | top 3: "
                  + ", ".join(ranking.head(3)["Feature"]), flush=True)
        scheme_rankings = pd.concat(scheme_rankings, ignore_index=True)
        stability_rows += stability(scheme_rankings, scheme)
        all_rankings.append(scheme_rankings)

    rankings = pd.concat(all_rankings, ignore_index=True)
    rankings.to_csv(RESULTS_DIR / "fs10_fold_rankings.csv", index=False)
    pd.DataFrame(all_times).to_csv(RESULTS_DIR / "fs10_ranking_times.csv", index=False)
    pd.DataFrame(stability_rows).to_csv(RESULTS_DIR / "fs10_stability.csv", index=False)

    # Final lists: highest mean consensus score over the grouped folds (as in one_second/)
    grouped = rankings[rankings["Scheme"] == "grouped"]
    final = (
        grouped.groupby("Feature")
        .agg(Mean_Consensus_Score=("Consensus Score", "mean"),
             Folds_in_Top25=("Combined Position", lambda p: int((p <= 25).sum())),
             Folds_in_Top17=("Combined Position", lambda p: int((p <= 17).sum())),
             Folds_in_Top12=("Combined Position", lambda p: int((p <= 12).sum())),
             Mean_Position=("Combined Position", "mean"))
        .reset_index()
        .sort_values(["Mean_Consensus_Score", "Feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    final.insert(0, "Final Rank", range(1, len(final) + 1))
    final.to_csv(RESULTS_DIR / "fs10_final_consensus.csv", index=False)
    for k in SUBSET_SIZES:
        final.head(k)[["Feature"]].to_csv(RESULTS_DIR / f"fs10_final_{k}_features.csv", index=False)

    frequency = (
        grouped.assign(**{f"in_top{k}": grouped["Combined Position"] <= k for k in SUBSET_SIZES})
        .groupby("Feature")[[f"in_top{k}" for k in SUBSET_SIZES]].sum()
        .sort_values(["in_top12", "in_top17", "in_top25"], ascending=False)
    )
    frequency.to_csv(RESULTS_DIR / "fs10_selection_frequency.csv")

    pd.set_option("display.width", 200)
    print(pd.DataFrame(stability_rows).round(3).to_string(index=False))
    print(final.head(25).round(4).to_string(index=False))
    print(pd.DataFrame(all_times).groupby("Scheme").mean(numeric_only=True).round(3).to_string())


if __name__ == "__main__":
    main()
