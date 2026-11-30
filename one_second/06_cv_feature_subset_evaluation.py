"""Step 6: Evaluate feature subsets of 8, 10, 15, 16, 20 and 25 features.

In each fold, the top-k features come from that fold's own ranking
(05_cv_feature_rankings.py), so no information leaks from the validation part.
Completed (fold, subset, model) runs are skipped if the script is restarted.

Outputs: results/r4_cv_feature_subsets_folds.csv
         results/r4_cv_feature_subsets_summary.csv
         results/r4_cv_feature_subsets_overall.csv
"""

from time import perf_counter

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import (
    FEATURE_COUNTS,
    MODELS,
    N_FOLDS,
    RANDOM_STATE,
    RESULTS_DIR,
    classification_metrics,
    continuous_scores,
    create_pipeline,
    development_and_test_indices,
    features_and_target,
    load_prepared_dataset,
    load_splits,
    mean_and_std,
)

RANKINGS_FILE = RESULTS_DIR / "r4_cv_fold_feature_rankings.csv"
FOLD_FILE = RESULTS_DIR / "r4_cv_feature_subsets_folds.csv"
SUMMARY_FILE = RESULTS_DIR / "r4_cv_feature_subsets_summary.csv"
OVERALL_FILE = RESULTS_DIR / "r4_cv_feature_subsets_overall.csv"

RESULT_COLUMNS = [
    "Fold", "Features", "Model",
    "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC",
    "Training Time (s)", "Prediction Time (s)",
]

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Training Time (s)",
    "Prediction Time (s)",
]


def load_fold_rankings(feature_columns):
    """Each fold's features in ranked order (best first), after checking the file."""
    rankings = pd.read_csv(RANKINGS_FILE)
    fold_features = {}

    for fold in range(1, N_FOLDS + 1):
        current = rankings[rankings["Fold"] == fold].sort_values("Combined Position")
        features = current["Feature"].tolist()

        if (
            len(features) != len(feature_columns)
            or set(features) != set(feature_columns)
            or current["Combined Position"].tolist() != list(range(1, len(features) + 1))
        ):
            raise ValueError(f"Feature ranking for fold {fold} is incomplete or invalid.")

        fold_features[fold] = features

    return fold_features


def summarize(results):
    """Per-classifier summary and the average across all seven classifiers."""
    summary = mean_and_std(results, ["Features", "Model"], METRICS)

    overall = (
        summary.groupby("Features")
        .agg(
            Mean_F1_Across_7_Models=("F1 Score mean", "mean"),
            Mean_Accuracy_Across_7_Models=("Accuracy mean", "mean"),
            Mean_Fit_Seconds_Across_7_Models=("Training Time (s) mean", "mean"),
        )
        .reset_index()
        .sort_values(["Mean_F1_Across_7_Models", "Features"], ascending=[False, True])
    )
    return summary, overall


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

    fold_features = load_fold_rankings(X_dev.columns)

    # Skip runs that are already saved.
    if FOLD_FILE.exists():
        results = pd.read_csv(FOLD_FILE)[RESULT_COLUMNS].to_dict("records")
    else:
        results = []

    completed = {(int(r["Fold"]), int(r["Features"]), r["Model"]) for r in results}

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    for fold_no, (train_pos, val_pos) in enumerate(cv.split(X_dev, y_dev), start=1):
        y_train = y_dev.iloc[train_pos]
        y_val = y_dev.iloc[val_pos]

        for feature_count in FEATURE_COUNTS:
            selected = fold_features[fold_no][:feature_count]
            X_train = X_dev.iloc[train_pos][selected]
            X_val = X_dev.iloc[val_pos][selected]
            newly_completed = 0

            for model_name in MODELS:
                if (fold_no, feature_count, model_name) in completed:
                    continue

                pipeline = create_pipeline(model_name)

                start = perf_counter()
                pipeline.fit(X_train, y_train)
                fit_time = perf_counter() - start

                start = perf_counter()
                predictions = pipeline.predict(X_val)
                prediction_time = perf_counter() - start

                scores = continuous_scores(pipeline, X_val)

                results.append({
                    "Fold": fold_no,
                    "Features": feature_count,
                    "Model": model_name,
                    **classification_metrics(y_val, predictions, scores),
                    "Training Time (s)": fit_time,
                    "Prediction Time (s)": prediction_time,
                })
                completed.add((fold_no, feature_count, model_name))
                newly_completed += 1

                # Save after each model to avoid losing progress.
                pd.DataFrame(results, columns=RESULT_COLUMNS).to_csv(FOLD_FILE, index=False)

            print(
                f"Fold {fold_no:2d}/{N_FOLDS} | {feature_count:2d} features | "
                f"{newly_completed} new models completed",
                flush=True,
            )

    expected = N_FOLDS * len(FEATURE_COUNTS) * len(MODELS)
    if len(completed) != expected:
        raise RuntimeError(f"Only {len(completed)} of {expected} runs were completed.")

    summary, overall = summarize(pd.DataFrame(results))
    summary.to_csv(SUMMARY_FILE, index=False)
    overall.to_csv(OVERALL_FILE, index=False)

    print("\nAverage across seven classifiers:")
    print(overall.round(4).to_string(index=False))

    print("\nLightGBM:")
    lightgbm = summary[summary["Model"] == "LightGBM"]
    print(
        lightgbm[["Features", "F1 Score mean", "F1 Score std", "ROC-AUC mean"]]
        .sort_values("Features")
        .round(4)
        .to_string(index=False)
    )
    print("\nBest subset by mean F1 across models:", int(overall.iloc[0]["Features"]), "features")
    print("Saved results in", RESULTS_DIR)


if __name__ == "__main__":
    main()
