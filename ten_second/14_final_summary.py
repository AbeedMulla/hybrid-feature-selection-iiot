"""Step 14: Summary tables from saved results (no training).

Outputs:
  results/holdout_efficiency.csv    holdout times (step 12) and peak memory (step 13),
                                    with % reductions compared with all 71 features
  results/cv_mean_vs_pooled.csv     CV results as the mean ± std over folds and
                                    pooled over all out-of-fold predictions
  results/final_feature_lists.csv   frozen top-25, top-15 and Paper 13 feature lists
  results/holdout_errors_by_category_detail.csv  holdout errors per category

Needs the prediction files from steps 8, 10 and 12, which are not included in
the repository.
"""

import json

import numpy as np
import pandas as pd

from common import PREPARED_10S, RESULTS_DIR, SPLITS_10S, all_metrics, load_dataset

METRICS = ["Accuracy", "Precision (attack)", "Recall (attack)", "F1 (attack)", "F1 (weighted)", "F1 (macro)", "ROC-AUC"]


def reduction(new, base):
    return (1 - new / base) * 100


def efficiency():
    """Holdout times and memory, with reductions compared with all 71 features.

    These are single runs. Prediction takes about 15-27 ms for 6,096 windows, so
    differences of a few ms are likely run-to-run noise. Peak memory includes
    about 215-235 MiB for Python, the libraries and the dataset, so the increase
    during fitting is reported as well.
    """
    results = pd.read_csv(RESULTS_DIR / "holdout_results.csv")
    memory = pd.read_csv(RESULTS_DIR / "holdout_memory_profile.csv")
    memory["Memory Increase During Fit (MiB)"] = memory["Peak RSS through fit (MiB)"] - memory["Peak RSS before fit (MiB)"]
    table = results.merge(memory[["Config", "Model", "Peak RSS (MiB)", "Peak RSS before fit (MiB)",
                                  "Memory Increase During Fit (MiB)"]], on=["Config", "Model"])
    table["Prediction Time (ms)"] = table["Prediction Time (s)"] * 1000
    table = table[["Config", "Model", "Features", "Training Time (s)", "Prediction Time (s)", "Prediction Time (ms)",
                   "Total Time (s)", "Peak RSS (MiB)", "Peak RSS before fit (MiB)", "Memory Increase During Fit (MiB)"]]
    for column in ["Training Time (s)", "Prediction Time (s)", "Total Time (s)", "Peak RSS (MiB)",
                   "Memory Increase During Fit (MiB)"]:
        base = table[table["Config"] == "All 71"].set_index("Model")[column]
        table[column.split(" (")[0] + " reduction (%)"] = [
            reduction(r[column], base[r["Model"]]) for _, r in table.iterrows()]
    table["Note"] = ("Single run. Prediction-time and peak-memory differences of this size are within "
                     "run-to-run variation; training-time reductions are the meaningful efficiency result.")
    return table


def errors_detail():
    """Holdout errors per category, with the number of scenarios or benign blocks."""
    df, _, _ = load_dataset(PREPARED_10S)
    groups = np.load(SPLITS_10S, allow_pickle=True)["groups"]
    preds = pd.read_csv(RESULTS_DIR / "holdout_predictions.csv.gz")
    preds["label2"] = df["label2"].to_numpy()[preds["row_id"]]
    preds["group"] = groups[preds["row_id"]]
    preds["error"] = preds["y_true"] != preds["y_pred"]
    rows = []
    for (config, model, label2), g in preds.groupby(["config", "model", "label2"], sort=False):
        rows.append({"Config": config, "Model": model, "label2": label2, "rows": len(g),
                     "groups (attack scenarios or 2-min benign blocks)": g["group"].nunique(),
                     "errors": int(g["error"].sum()), "error_rate": g["error"].mean(),
                     "groups_with_errors": g.loc[g["error"], "group"].nunique()})
    return pd.DataFrame(rows)


def mean_vs_pooled():
    summary = pd.read_csv(RESULTS_DIR / "fs10_subset_summary.csv")
    oof = pd.concat([pd.read_csv(RESULTS_DIR / "fs10_oof_predictions.csv.gz"),
                     pd.read_csv(RESULTS_DIR / "fs10_oof_predictions_top15.csv.gz")])
    rows = []
    for (scheme, config, model), g in oof.groupby(["scheme", "config", "model"], sort=False):
        s = summary[(summary["Scheme"] == scheme) & (summary["Config"] == config) & (summary["Model"] == model)].iloc[0]
        pooled = all_metrics(g["y_true"], g["y_pred"], g["p_attack"])
        row = {"Scheme": scheme, "Config": config, "Model": model}
        for metric in METRICS:
            row[f"{metric} mean"] = s[f"{metric} mean"]
            row[f"{metric} std"] = s[f"{metric} std"]
            row[f"{metric} pooled"] = pooled[metric]
        row.update({k: pooled[k] for k in ["TN", "FP", "FN", "TP"]})
        rows.append(row)
    order = ["All 71", "Hybrid top-25", "Hybrid top-17", "Hybrid top-15", "Hybrid top-12", "Paper 13 (partial)"]
    table = pd.DataFrame(rows)
    table["_o"] = table["Config"].map(order.index)
    return table.sort_values(["Scheme", "_o", "Model"]).drop(columns="_o")


def feature_lists():
    frozen = json.loads((RESULTS_DIR / "frozen_configuration.json").read_text())["configurations"]
    lists = {name: frozen[name] for name in ["Final consensus top-25", "Final consensus top-15", "Paper 13 (partial)"]}
    longest = max(len(v) for v in lists.values())
    return pd.DataFrame({"Rank": range(1, longest + 1),
                         **{k: v + [""] * (longest - len(v)) for k, v in lists.items()}})


def main():
    eff = efficiency()
    eff.to_csv(RESULTS_DIR / "holdout_efficiency.csv", index=False)
    mvp = mean_vs_pooled()
    mvp.to_csv(RESULTS_DIR / "cv_mean_vs_pooled.csv", index=False)
    feature_lists().to_csv(RESULTS_DIR / "final_feature_lists.csv", index=False)
    errors_detail().to_csv(RESULTS_DIR / "holdout_errors_by_category_detail.csv", index=False)

    pd.set_option("display.width", 250)
    print(eff.round(3).to_string(index=False))
    show = mvp[["Scheme", "Config", "Model", "Accuracy mean", "Accuracy std", "Accuracy pooled",
                "F1 (attack) mean", "F1 (attack) pooled", "F1 (weighted) pooled"]].copy()
    for c in show.columns[3:]:
        show[c] = (show[c] * 100).round(2)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
