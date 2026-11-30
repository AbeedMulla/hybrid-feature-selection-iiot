"""Step 8: Compare feature sets on the 10-second development data (no holdout).

Feature sets, each tested with Random Forest and LightGBM:
- All 71 features
- Hybrid top 25, 17 and 12, taken from each fold's own ranking (step 7)
- Paper 13 (partial): the 13 numerical features of the 17-feature subset in
  Firouzi et al. (Table 7). Their 4 list-type features (Data Types List,
  IPs Dst, MACs Src, Ports All) are not available, so this is only a partial
  comparison, not a reproduction of their method.

Both the grouped (main) and session (robustness) folds are used.

Unavoidable errors: if identical feature vectors in a validation fold have
different labels, any classifier must get at least the smaller label count
wrong. Errors above that count could in principle be avoided.

Outputs: results/fs10_subset_folds.csv, results/fs10_subset_summary.csv,
         results/fs10_subset_paired_vs71.csv, results/fs10_subset_pooled.csv,
         results/fs10_dev_ceilings.csv, results/fs10_oof_predictions.csv.gz
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score

from common import (
    PAPER_13,
    PREPARED_10S,
    RESULTS_DIR,
    SPLITS_10S,
    SPLITS_SESSION,
    all_metrics,
    conflict_ceiling,
    create_pipeline,
    load_dataset,
)

MODELS = ["Random Forest", "LightGBM"]
CONFIGS = ["All 71", "Hybrid top-25", "Hybrid top-17", "Hybrid top-12", "Paper 13 (partial)"]
METRICS = ["Accuracy", "Precision (attack)", "Recall (attack)", "F1 (attack)", "F1 (weighted)",
           "F1 (macro)", "ROC-AUC", "Precision (weighted)", "Training Time (s)", "Prediction Time (s)"]


def features_for(config, fold_ranking, all_features):
    if config == "All 71":
        return list(all_features)
    if config == "Paper 13 (partial)":
        return PAPER_13
    k = int(config.split("-")[1])
    return fold_ranking.sort_values("Combined Position").head(k)["Feature"].tolist()


def paired_vs_71(folds_df):
    """Fold-by-fold difference from all 71 features (same folds, same model).

    se_diff = sd / sqrt(10) treats the folds as independent. They are not
    (training folds overlap), so it underestimates the uncertainty. For training
    time, lower is better.
    """
    index = ["Scheme", "Model", "Fold"]
    base = folds_df[folds_df["Config"] == "All 71"].set_index(index)
    rows = []
    for (scheme, config, model), g in folds_df.groupby(["Scheme", "Config", "Model"], sort=False):
        if config == "All 71":
            continue
        g = g.set_index(index)
        for metric in ["Accuracy", "F1 (attack)", "F1 (weighted)", "Training Time (s)"]:
            diff = g[metric] - base.loc[g.index, metric]
            improved = diff <= 0 if metric == "Training Time (s)" else diff >= 0
            rows.append({"Scheme": scheme, "Config": config, "Model": model, "Metric": metric,
                         "mean_diff": diff.mean(), "sd_diff": diff.std(),
                         "se_diff": diff.std() / np.sqrt(len(diff)),
                         "folds_improved_or_equal": int(improved.sum())})
    return pd.DataFrame(rows)


def unavoidable_errors(X_part, y_part):
    keys = pd.util.hash_pandas_object(X_part, index=False)
    return int(pd.crosstab(keys, y_part).min(axis=1).sum())


def main():
    df, X, y = load_dataset(PREPARED_10S)
    assert set(PAPER_13) <= set(X.columns) and len(PAPER_13) == 13
    splits = np.load(SPLITS_10S, allow_pickle=True)
    dev_idx = splits["dev_idx"]
    X_dev = X.iloc[dev_idx].reset_index(drop=True)
    y_dev = pd.Series(y.to_numpy()[dev_idx])

    schemes = {
        "grouped": splits["dev_fold_grouped"],
        "session": np.load(SPLITS_SESSION)["dev_fold_session"],
    }
    rankings = pd.read_csv(RESULTS_DIR / "fs10_fold_rankings.csv")

    rows, predictions = [], []
    for scheme, folds in schemes.items():
        for k in range(1, folds.max() + 1):
            val = folds == k
            train = ~val
            fold_ranking = rankings[(rankings["Scheme"] == scheme) & (rankings["Fold"] == k)]
            for config in CONFIGS:
                cols = features_for(config, fold_ranking, X_dev.columns)
                X_train, X_val = X_dev.loc[train, cols], X_dev.loc[val, cols]
                y_train, y_val = y_dev[train].to_numpy(), y_dev[val].to_numpy()
                floor = unavoidable_errors(X_val, y_dev[val])

                for model_name in MODELS:
                    pipeline = create_pipeline(model_name)
                    start = perf_counter()
                    pipeline.fit(X_train, y_train)
                    fit_time = perf_counter() - start

                    start = perf_counter()
                    y_pred = pipeline.predict(X_val)
                    predict_time = perf_counter() - start
                    y_score = pipeline.predict_proba(X_val)[:, 1]

                    metrics = all_metrics(y_val, y_pred, y_score)
                    errors = metrics["FP"] + metrics["FN"]
                    rows.append({
                        "Scheme": scheme, "Fold": k, "Config": config, "Model": model_name,
                        "Features": len(cols), **metrics,
                        "Precision (weighted)": precision_score(y_val, y_pred, average="weighted"),
                        "Training Time (s)": fit_time, "Prediction Time (s)": predict_time,
                        "Errors": errors, "Unavoidable Errors": floor, "Reducible Errors": errors - floor,
                        "Fold Accuracy Ceiling": 1 - floor / len(y_val),
                    })
                    predictions.append(pd.DataFrame({
                        "row_id": dev_idx[val], "scheme": scheme, "fold": k, "config": config,
                        "model": model_name, "y_true": y_val, "y_pred": y_pred, "p_attack": y_score}))
            print(f"{scheme} fold {k} done", flush=True)

    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(RESULTS_DIR / "fs10_subset_folds.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS_DIR / "fs10_oof_predictions.csv.gz", index=False)

    keys = ["Scheme", "Config", "Model"]
    summary = folds_df.groupby(keys, sort=False)[METRICS + ["Features"]].agg(["mean", "std"])
    summary.columns = [f"{m} {s}" for m, s in summary.columns]
    summary.reset_index().to_csv(RESULTS_DIR / "fs10_subset_summary.csv", index=False)

    paired_vs_71(folds_df).to_csv(RESULTS_DIR / "fs10_subset_paired_vs71.csv", index=False)

    # Totals over all folds: confusion matrix and error types
    pooled = folds_df.groupby(keys, sort=False)[["TN", "FP", "FN", "TP", "Errors", "Unavoidable Errors",
                                                 "Reducible Errors"]].sum().reset_index()
    pooled["Pooled Accuracy"] = 1 - pooled["Errors"] / len(dev_idx)
    pooled["Pooled Accuracy Ceiling"] = 1 - pooled["Unavoidable Errors"] / len(dev_idx)
    pooled.to_csv(RESULTS_DIR / "fs10_subset_pooled.csv", index=False)

    # Accuracy ceilings on all development records for the fixed feature lists
    ceilings = [{"Partition": "10-s development (all rows)", "Features": "All 71", **conflict_ceiling(X_dev, y_dev)},
                {"Partition": "10-s development (all rows)", "Features": "Paper 13 (partial)",
                 **conflict_ceiling(X_dev[PAPER_13], y_dev)}]
    for k in [25, 17, 12]:
        final = pd.read_csv(RESULTS_DIR / f"fs10_final_{k}_features.csv")["Feature"].tolist()
        ceilings.append({"Partition": "10-s development (all rows)", "Features": f"Final consensus top-{k}",
                         **conflict_ceiling(X_dev[final], y_dev)})
    pd.DataFrame(ceilings).to_csv(RESULTS_DIR / "fs10_dev_ceilings.csv", index=False)

    pd.set_option("display.width", 250)
    show = ["Accuracy mean", "Accuracy std", "F1 (attack) mean", "F1 (weighted) mean", "Training Time (s) mean"]
    print(summary[show].round(4).to_string())
    print(pd.DataFrame(ceilings).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
