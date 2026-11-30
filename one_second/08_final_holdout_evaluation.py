"""Step 8: Choose the final 25 features and evaluate on the 20% holdout test set.

The final ranking averages each feature's consensus score across the ten
cross-validation folds. All classifiers are trained on the full 80% development
set with 71 and with 25 features, then evaluated on the holdout set. The
Top 3, Top 5 and Top 7 hard majority-voting ensembles are also evaluated.

Note: the holdout set is never used for training or feature selection, but the
same fixed test partition was also evaluated in earlier rounds of experiments,
so it is not a completely unseen test set.

Outputs: results/r4_final_feature_consensus.csv
         results/r4_final_25_features.csv
         results/r4_final_test_results.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from common import (
    ENSEMBLES,
    MODELS,
    N_FOLDS,
    N_SELECTED,
    RESULTS_DIR,
    classification_metrics,
    continuous_scores,
    create_pipeline,
    features_and_target,
    load_prepared_dataset,
    load_splits,
)

RANKINGS_FILE = RESULTS_DIR / "r4_cv_fold_feature_rankings.csv"
CONSENSUS_FILE = RESULTS_DIR / "r4_final_feature_consensus.csv"
SELECTED_FILE = RESULTS_DIR / "r4_final_25_features.csv"
RESULTS_FILE = RESULTS_DIR / "r4_final_test_results.csv"


def holdout_metrics(y_true, y_pred, y_score):
    """Classification metrics plus confusion-matrix counts and error rates."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        **classification_metrics(y_true, y_pred, y_score),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "False Negative Rate": float(fn / (fn + tp)),
        "False Positive Rate": float(fp / (fp + tn)),
    }


def final_feature_ranking(rankings, feature_columns):
    """Average each feature's consensus score across the ten folds."""
    if set(rankings["Fold"].unique()) != set(range(1, N_FOLDS + 1)):
        raise ValueError("The fold ranking file must contain all ten folds.")

    for fold in range(1, N_FOLDS + 1):
        block = rankings.loc[rankings["Fold"] == fold]
        if (
            len(block) != len(feature_columns)
            or set(block["Feature"]) != set(feature_columns)
            or set(block["Combined Position"]) != set(range(1, len(feature_columns) + 1))
        ):
            raise ValueError(f"Feature ranking for fold {fold} is incomplete or invalid.")

    final_ranking = (
        rankings.groupby("Feature")
        .agg(
            Mean_Consensus_Score=("Consensus Score", "mean"),
            Folds_in_Top25=(
                "Combined Position",
                lambda positions: int((positions <= N_SELECTED).sum()),
            ),
            Mean_Position=("Combined Position", "mean"),
        )
        .reset_index()
        .sort_values(["Mean_Consensus_Score", "Feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    final_ranking.insert(0, "Final Rank", range(1, len(final_ranking) + 1))
    return final_ranking


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    print("Loading data and saved 80/20 partition...", flush=True)
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    splits = load_splits()
    dev_idx = np.concatenate([splits["train_idx"], splits["val_idx"]])
    test_idx = splits["test_idx"]

    # Check that the development and test sets are separate and complete.
    if (
        len(np.unique(dev_idx)) != len(dev_idx)
        or len(np.unique(test_idx)) != len(test_idx)
        or len(np.intersect1d(dev_idx, test_idx)) != 0
        or len(dev_idx) + len(test_idx) != len(df)
        or set(y.unique()) != {0, 1}
    ):
        raise ValueError("The saved split is not a valid development/test partition.")

    X_dev, X_test = X.iloc[dev_idx], X.iloc[test_idx]
    y_dev, y_test = y.iloc[dev_idx], y.iloc[test_idx]

    print(
        f"Development: {len(dev_idx):,} | Test: {len(test_idx):,} | "
        f"Features: {X.shape[1]}",
        flush=True,
    )

    # Final feature selection uses only the development-fold rankings.
    final_ranking = final_feature_ranking(pd.read_csv(RANKINGS_FILE), X.columns)
    final_ranking.to_csv(CONSENSUS_FILE, index=False)

    selected = final_ranking.head(N_SELECTED)["Feature"].tolist()
    pd.DataFrame({"Feature": selected}).to_csv(SELECTED_FILE, index=False)
    print("Final top 10:", ", ".join(selected[:10]), flush=True)

    rows = []
    selected_predictions = {}
    selected_fit_times = {}
    selected_predict_times = {}

    configurations = [("71 features", list(X.columns)), ("25 features", selected)]

    for label, columns in configurations:
        print(f"\nEvaluating {label}...", flush=True)

        for name in MODELS:
            model = create_pipeline(name)

            # Column selection is inside the timed region, as in the thesis runs.
            start = perf_counter()
            model.fit(X_dev[columns], y_dev)
            fit_time = perf_counter() - start

            start = perf_counter()
            prediction = model.predict(X_test[columns]).astype(int)
            predict_time = perf_counter() - start

            score = continuous_scores(model, X_test[columns])

            entry = {
                "Configuration": label,
                "Model": name,
                "Type": "Individual",
                "Features": len(columns),
                "Fit Time (s)": fit_time,
                "Predict Time (s)": predict_time,
                **holdout_metrics(y_test, prediction, score),
            }
            rows.append(entry)

            # Keep 25-feature predictions and times for the voting ensembles.
            if label == "25 features":
                selected_predictions[name] = prediction
                selected_fit_times[name] = fit_time
                selected_predict_times[name] = predict_time

            print(
                f"  {name:14s} | F1 {entry['F1 Score']:.4f} | "
                f"Recall {entry['Recall']:.4f} | Fit {fit_time:.2f}s",
                flush=True,
            )

        pd.DataFrame(rows).to_csv(RESULTS_FILE, index=False)

    print("\nEvaluating hard majority-voting ensembles...", flush=True)

    for label, members in ENSEMBLES.items():
        # Hard majority vote; the vote fraction is used as a score for ROC-AUC.
        start = perf_counter()
        votes = np.column_stack([selected_predictions[m] for m in members]).sum(axis=1)
        required_votes = len(members) // 2 + 1
        prediction = (votes >= required_votes).astype(int)
        vote_fraction = votes / len(members)
        voting_time = perf_counter() - start

        entry = {
            "Configuration": "25 features",
            "Model": label,
            "Type": "Hard majority vote",
            "Features": N_SELECTED,
            "Fit Time (s)": sum(selected_fit_times[m] for m in members),
            "Predict Time (s)": (
                sum(selected_predict_times[m] for m in members) + voting_time
            ),
            **holdout_metrics(y_test, prediction, vote_fraction),
        }
        rows.append(entry)

        print(
            f"  {label:5s} | F1 {entry['F1 Score']:.4f} | Recall {entry['Recall']:.4f}",
            flush=True,
        )

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_FILE, index=False)

    display = results[
        ["Configuration", "Model", "Accuracy", "Precision", "Recall",
         "F1 Score", "ROC-AUC", "Fit Time (s)"]
    ].copy()
    for metric in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]:
        display[metric] = (100 * display[metric]).round(2)

    print("\nFinal holdout results (%):")
    print(display.to_string(index=False))
    print("\nSaved:", RESULTS_FILE)


if __name__ == "__main__":
    main()
