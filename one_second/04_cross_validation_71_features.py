"""Step 4: Ten-fold cross-validation of the seven classifiers using all 71 features.

This is the full-feature baseline. Only the 80% development set is used.

Outputs: results/r4_cv_71_fold_results.csv
         results/r4_cv_71_summary.csv
"""

from time import perf_counter

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import (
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

FOLD_FILE = RESULTS_DIR / "r4_cv_71_fold_results.csv"
SUMMARY_FILE = RESULTS_DIR / "r4_cv_71_summary.csv"

METRICS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC",
    "Training Time (s)",
    "Prediction Time (s)",
]


def summarize(results):
    """Mean and standard deviation per classifier, best F1 first."""
    summary = mean_and_std(results, "Model", METRICS)
    return summary.sort_values("F1 Score mean", ascending=False)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading dataset...", flush=True)
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    development_idx, test_idx = development_and_test_indices(load_splits())
    X_dev = X.iloc[development_idx].reset_index(drop=True)
    y_dev = y.iloc[development_idx].reset_index(drop=True)

    print(f"Development: {len(X_dev):,} rows | Test excluded: {len(test_idx):,} rows", flush=True)

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X_dev, y_dev))
    results = []

    for model_name in MODELS:
        print(f"\nModel: {model_name}", flush=True)

        for fold_number, (train_pos, val_pos) in enumerate(folds, start=1):
            X_train, X_val = X_dev.iloc[train_pos], X_dev.iloc[val_pos]
            y_train, y_val = y_dev.iloc[train_pos], y_dev.iloc[val_pos]

            pipeline = create_pipeline(model_name)

            # Preprocessing and classifier are fitted on the training fold only.
            start = perf_counter()
            pipeline.fit(X_train, y_train)
            training_time = perf_counter() - start

            start = perf_counter()
            predictions = pipeline.predict(X_val)
            prediction_time = perf_counter() - start

            scores = continuous_scores(pipeline, X_val)
            metrics = classification_metrics(y_val, predictions, scores)

            results.append({
                "Model": model_name,
                "Fold": fold_number,
                "Features": X_dev.shape[1],
                **metrics,
                "Training Time (s)": training_time,
                "Prediction Time (s)": prediction_time,
            })

            print(
                f"Fold {fold_number:2d}/{N_FOLDS} | "
                f"Accuracy: {metrics['Accuracy']:.4f} | "
                f"F1: {metrics['F1 Score']:.4f} | "
                f"AUC: {metrics['ROC-AUC']:.4f} | "
                f"Fit: {training_time:.2f}s",
                flush=True,
            )

            # Save progress after every fold.
            pd.DataFrame(results).to_csv(FOLD_FILE, index=False)

    summary = summarize(pd.DataFrame(results))
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\nCross-validation summary:")
    print(
        summary[
            [
                "Model",
                "Accuracy mean",
                "F1 Score mean",
                "F1 Score std",
                "ROC-AUC mean",
                "Training Time (s) mean",
                "Prediction Time (s) mean",
            ]
        ].round(4).to_string(index=False)
    )
    print("\nSaved results in", RESULTS_DIR)


if __name__ == "__main__":
    main()
