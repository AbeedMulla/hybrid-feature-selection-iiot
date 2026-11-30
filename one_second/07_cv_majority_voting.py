"""Step 7: Ten-fold evaluation of hard majority-voting ensembles (25 features).

Each fold uses its own top-25 features. Every classifier is trained once per
fold, and the Top 3, Top 5 and Top 7 ensembles combine their 0/1 predictions.
Completed folds are skipped if the script is restarted.

Outputs: results/r4_majority_voting_folds.csv
         results/r4_majority_voting_summary.csv
         results/r4_majority_vs_individual_25.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

from common import (
    ENSEMBLES,
    MODELS,
    N_FOLDS,
    N_SELECTED,
    RANDOM_STATE,
    RESULTS_DIR,
    classification_metrics,
    create_pipeline,
    development_and_test_indices,
    features_and_target,
    load_prepared_dataset,
    load_splits,
    mean_and_std,
)

RANKINGS_FILE = RESULTS_DIR / "r4_cv_fold_feature_rankings.csv"
SUBSET_SUMMARY_FILE = RESULTS_DIR / "r4_cv_feature_subsets_summary.csv"
FOLD_FILE = RESULTS_DIR / "r4_majority_voting_folds.csv"
SUMMARY_FILE = RESULTS_DIR / "r4_majority_voting_summary.csv"
COMPARISON_FILE = RESULTS_DIR / "r4_majority_vs_individual_25.csv"

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "Vote-fraction ROC-AUC",
    "Combined Fit Time (s)",
    "Combined Prediction Time (s)",
]


def summarize(fold_results):
    summary = mean_and_std(fold_results, ["Ensemble", "Members", "Features"], METRICS)
    return summary.sort_values("Members")


def compare_with_individual(summary):
    """Combine ensemble results with the individual 25-feature classifier results."""
    individual = pd.read_csv(SUBSET_SUMMARY_FILE)
    individual = individual[individual["Features"] == N_SELECTED]

    rows = []
    for _, item in individual.iterrows():
        rows.append({
            "Model": item["Model"],
            "Type": "Individual",
            "F1 Mean": item["F1 Score mean"],
            "F1 Std": item["F1 Score std"],
            "Accuracy Mean": item["Accuracy mean"],
            "Recall Mean": item["Recall mean"],
        })
    for _, item in summary.iterrows():
        rows.append({
            "Model": item["Ensemble"],
            "Type": "Majority Voting",
            "F1 Mean": item["F1 Score mean"],
            "F1 Std": item["F1 Score std"],
            "Accuracy Mean": item["Accuracy mean"],
            "Recall Mean": item["Recall mean"],
        })

    return pd.DataFrame(rows).sort_values("F1 Mean", ascending=False)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading dataset...", flush=True)
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    development_idx, test_idx = development_and_test_indices(load_splits())
    X_dev = X.iloc[development_idx].reset_index(drop=True)
    y_dev = y.iloc[development_idx].reset_index(drop=True)

    print("Development records:", len(X_dev))
    print("Reserved test records:", len(test_idx))

    # Top-25 features of each fold
    rankings = pd.read_csv(RANKINGS_FILE)
    fold_features = {}
    for fold in range(1, N_FOLDS + 1):
        current = rankings[rankings["Fold"] == fold].sort_values("Combined Position")
        if len(current) != X_dev.shape[1] or set(current["Feature"]) != set(X_dev.columns):
            raise ValueError(f"Feature ranking for fold {fold} is incomplete or invalid.")
        fold_features[fold] = current["Feature"].head(N_SELECTED).tolist()

    # Skip folds that are already saved.
    saved = pd.read_csv(FOLD_FILE) if FOLD_FILE.exists() else pd.DataFrame()

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for fold_no, (train_pos, val_pos) in enumerate(cv.split(X_dev, y_dev), start=1):
        if not saved.empty:
            previous = saved[saved["Fold"] == fold_no]
            if len(previous) == len(ENSEMBLES) and set(previous["Ensemble"]) == set(ENSEMBLES):
                print(f"Fold {fold_no}/{N_FOLDS} already completed.")
                continue

        selected = fold_features[fold_no]
        X_train = X_dev.iloc[train_pos][selected]
        X_val = X_dev.iloc[val_pos][selected]
        y_train = y_dev.iloc[train_pos]
        y_val = y_dev.iloc[val_pos]

        predictions, fit_times, prediction_times = {}, {}, {}
        print(f"\nFold {fold_no}/{N_FOLDS}: training classifiers...", flush=True)

        # Train each classifier once per fold; the ensembles reuse its predictions.
        for name in MODELS:
            pipeline = create_pipeline(name)

            start = perf_counter()
            pipeline.fit(X_train, y_train)
            fit_times[name] = perf_counter() - start

            start = perf_counter()
            predictions[name] = pipeline.predict(X_val).astype(int)
            prediction_times[name] = perf_counter() - start

            print(f"  {name}: {fit_times[name]:.2f}s", flush=True)

        fold_results = []
        for ensemble_name, members in ENSEMBLES.items():
            # Hard majority vote: attack if more than half of the members say attack.
            # The vote fraction is used as a score for ROC-AUC.
            start = perf_counter()
            votes = np.column_stack([predictions[name] for name in members]).sum(axis=1)
            required_votes = len(members) // 2 + 1
            final_predictions = (votes >= required_votes).astype(int)
            vote_fraction = votes / len(members)
            voting_time = perf_counter() - start

            metrics = classification_metrics(y_val, final_predictions, vote_fraction)
            metrics["Vote-fraction ROC-AUC"] = metrics.pop("ROC-AUC")

            tn, fp, fn, tp = confusion_matrix(y_val, final_predictions, labels=[0, 1]).ravel()

            result = {
                "Fold": fold_no,
                "Ensemble": ensemble_name,
                "Members": len(members),
                "Features": N_SELECTED,
                **metrics,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                # An ensemble's cost is the sum of its members' costs plus the voting step.
                "Combined Fit Time (s)": sum(fit_times[name] for name in members),
                "Combined Prediction Time (s)": (
                    sum(prediction_times[name] for name in members) + voting_time
                ),
            }
            fold_results.append(result)

            print(
                f"  {ensemble_name} | F1: {result['F1 Score']:.4f} | "
                f"Recall: {result['Recall']:.4f}",
                flush=True,
            )

        # Save after each fold.
        new_results = pd.DataFrame(fold_results)
        if saved.empty:
            saved = new_results
        else:
            saved = pd.concat([saved[saved["Fold"] != fold_no], new_results], ignore_index=True)
        saved.to_csv(FOLD_FILE, index=False)

    if len(saved) != N_FOLDS * len(ENSEMBLES):
        raise RuntimeError("Majority-voting results are incomplete.")

    summary = summarize(saved)
    summary.to_csv(SUMMARY_FILE, index=False)

    comparison = compare_with_individual(summary)
    comparison.to_csv(COMPARISON_FILE, index=False)

    print("\nMajority voting summary:")
    print(
        summary[
            [
                "Ensemble",
                "Accuracy mean",
                "Precision mean",
                "Recall mean",
                "F1 Score mean",
                "F1 Score std",
                "Vote-fraction ROC-AUC mean",
                "Combined Fit Time (s) mean",
            ]
        ].round(4).to_string(index=False)
    )
    print("\nIndividual classifiers vs ensembles:")
    print(comparison.round(4).to_string(index=False))
    print("\nSaved results in", RESULTS_DIR)


if __name__ == "__main__":
    main()
