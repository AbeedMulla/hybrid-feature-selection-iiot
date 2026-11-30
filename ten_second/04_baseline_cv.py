"""Step 4: Baseline cross-validation with all 71 features (development data only).

Random Forest and LightGBM, ten folds, in four settings:
- 10-second windows, grouped folds (main setting)
- 10-second windows, row-level folds (secondary; overlapping windows can leak)
- 1-second development records, grouped folds
- 1-second development records, row-level folds (the same folds as one_second/)

Training and prediction are timed with perf_counter, as in the one-second
experiments. Memory is measured later, for the final configurations only.

Outputs: results/baseline_cv_folds.csv, results/baseline_cv_summary.csv,
         results/baseline_cv_pooled.csv, results/baseline_errors_by_category.csv,
         results/oof_predictions_<window>_<scheme>.csv.gz,
         results/metadata_10sec.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd

from common import (
    PREPARED_1S,
    PREPARED_10S,
    RESULTS_DIR,
    SPLITS_1S_DEV,
    SPLITS_10S,
    all_metrics,
    all_zero_mask,
    create_pipeline,
    load_dataset,
)

MODELS = ["Random Forest", "LightGBM"]
METRICS = ["Accuracy", "Precision (attack)", "Recall (attack)", "F1 (attack)",
           "F1 (weighted)", "F1 (macro)", "ROC-AUC", "Training Time (s)", "Prediction Time (s)"]


def run_cv(X_dev, y_dev, folds, window, scheme, row_ids):
    fold_rows, predictions = [], []

    for model_name in MODELS:
        for k in range(1, folds.max() + 1):
            train, val = folds != k, folds == k
            pipeline = create_pipeline(model_name)

            start = perf_counter()
            pipeline.fit(X_dev[train], y_dev[train])
            fit_time = perf_counter() - start

            start = perf_counter()
            y_pred = pipeline.predict(X_dev[val])
            predict_time = perf_counter() - start

            y_score = pipeline.predict_proba(X_dev[val])[:, 1]

            fold_rows.append({
                "Window": window, "Scheme": scheme, "Model": model_name, "Fold": k,
                **all_metrics(y_dev[val], y_pred, y_score),
                "Training Time (s)": fit_time, "Prediction Time (s)": predict_time,
            })
            predictions.append(pd.DataFrame({
                "row_id": row_ids[val], "model": model_name, "fold": k,
                "y_true": y_dev[val], "y_pred": y_pred, "p_attack": y_score,
            }))
            print(f"{window} {scheme:9s} {model_name:13s} fold {k:2d} | "
                  f"acc {fold_rows[-1]['Accuracy']:.4f} F1 {fold_rows[-1]['F1 (attack)']:.4f} "
                  f"| fit {fit_time:.2f}s", flush=True)

    return fold_rows, pd.concat(predictions, ignore_index=True)


def main():
    df10, X10, y10 = load_dataset(PREPARED_10S)
    df1, X1, y1 = load_dataset(PREPARED_1S)
    s10 = np.load(SPLITS_10S, allow_pickle=True)
    s1 = np.load(SPLITS_1S_DEV, allow_pickle=True)

    # Metadata for error analysis (not features)
    meta = df10[["label2", "label3", "label_full", "device_name", "timestamp_start"]].copy()
    meta.insert(0, "row_id", np.arange(len(df10)))
    meta["group"] = s10["groups"]
    meta["all_zero"] = all_zero_mask(X10)
    meta["partition"] = "development"
    meta.loc[s10["test_idx"], "partition"] = "holdout"
    meta.to_csv(RESULTS_DIR / "metadata_10sec.csv", index=False)

    runs = [
        ("10s", "grouped", X10, y10, s10["dev_idx"], s10["dev_fold_grouped"]),
        ("10s", "row-level", X10, y10, s10["dev_idx"], s10["dev_fold_row_level"]),
        ("1s", "grouped", X1, y1, s1["dev_idx"], s1["dev_fold_grouped"]),
        ("1s", "row-level", X1, y1, s1["dev_idx"], s1["dev_fold_row_level"]),
    ]

    all_folds, pooled, error_rows = [], [], []
    for window, scheme, X, y, dev_idx, folds in runs:
        # Holdout rows are never passed to this function.
        X_dev = X.iloc[dev_idx].reset_index(drop=True)
        y_dev = y.to_numpy()[dev_idx]
        fold_rows, preds = run_cv(X_dev, y_dev, folds, window, scheme, dev_idx)
        all_folds += fold_rows
        preds.to_csv(RESULTS_DIR / f"oof_predictions_{window}_{scheme}.csv.gz", index=False)

        source = df10 if window == "10s" else df1
        zero = all_zero_mask(X)
        for model_name, p in preds.groupby("model"):
            pooled.append({"Window": window, "Scheme": scheme, "Model": model_name,
                           **all_metrics(p["y_true"], p["y_pred"], p["p_attack"])})
            labelled = p.assign(label2=source["label2"].to_numpy()[p["row_id"]],
                                all_zero=zero[p["row_id"]])
            labelled["error"] = labelled["y_true"] != labelled["y_pred"]
            for (label2, is_zero), g in labelled.groupby(["label2", "all_zero"]):
                error_rows.append({"Window": window, "Scheme": scheme, "Model": model_name,
                                   "label2": label2, "all_zero": is_zero, "rows": len(g),
                                   "errors": int(g["error"].sum()), "error_rate": g["error"].mean()})

    folds_df = pd.DataFrame(all_folds)
    folds_df.to_csv(RESULTS_DIR / "baseline_cv_folds.csv", index=False)
    summary = folds_df.groupby(["Window", "Scheme", "Model"], sort=False)[METRICS].agg(["mean", "std"])
    summary.columns = [f"{m} {s}" for m, s in summary.columns]
    summary.reset_index().to_csv(RESULTS_DIR / "baseline_cv_summary.csv", index=False)
    pd.DataFrame(pooled).to_csv(RESULTS_DIR / "baseline_cv_pooled.csv", index=False)
    pd.DataFrame(error_rows).to_csv(RESULTS_DIR / "baseline_errors_by_category.csv", index=False)

    pd.set_option("display.width", 250)
    show = [c for c in summary.columns if c.endswith("mean")]
    print(summary[show].round(4).to_string())


if __name__ == "__main__":
    main()
