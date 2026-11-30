"""Step 12: Evaluate the frozen configurations on the 10-second holdout.

Feature lists and settings come from results/frozen_configuration.json. Each
model is trained once on all development records and tested once on the
holdout. As in the one-second final evaluation, column selection, fitting and
prediction are inside the timed sections. Memory is measured separately in
step 13.

Outputs: results/holdout_results.csv, results/holdout_predictions.csv.gz,
         results/holdout_errors_by_category.csv, results/holdout_ceilings.csv
"""

import hashlib
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score

from common import (
    PREPARED_10S,
    RESULTS_DIR,
    SPLITS_10S,
    all_metrics,
    conflict_ceiling,
    create_pipeline,
    load_dataset,
)

FROZEN = json.loads((RESULTS_DIR / "frozen_configuration.json").read_text())
MODELS = ["LightGBM", "Random Forest"]   # same order as one_second/


def frozen_features(name, all_features):
    value = FROZEN["configurations"][name]
    return list(all_features) if name == "All 71" else value


def main():
    if (RESULTS_DIR / "holdout_results.csv").exists():
        raise SystemExit("Holdout results already exist; the holdout is evaluated only once.")
    if hashlib.sha256(SPLITS_10S.read_bytes()).hexdigest() != FROZEN["split_file_sha256"]:
        raise SystemExit("Split file differs from the frozen configuration.")

    df, X, y = load_dataset(PREPARED_10S)
    splits = np.load(SPLITS_10S, allow_pickle=True)
    dev_idx, test_idx = splits["dev_idx"], splits["test_idx"]
    X_dev, X_test = X.iloc[dev_idx], X.iloc[test_idx]
    y_dev, y_test = y.iloc[dev_idx], y.iloc[test_idx]

    rows, predictions, error_rows, ceilings = [], [], [], []
    for config in FROZEN["configurations"]:
        cols = frozen_features(config, X.columns)
        ceiling = conflict_ceiling(X_test[cols], y_test)
        ceilings.append({"Partition": "10-s holdout", "Config": config, "Features": len(cols), **ceiling})

        for model_name in MODELS:
            model = create_pipeline(model_name)

            start = perf_counter()
            model.fit(X_dev[cols], y_dev)
            fit_time = perf_counter() - start

            start = perf_counter()
            y_pred = model.predict(X_test[cols]).astype(int)
            predict_time = perf_counter() - start

            y_score = model.predict_proba(X_test[cols])[:, 1]
            metrics = all_metrics(y_test, y_pred, y_score)
            errors = metrics["FP"] + metrics["FN"]
            rows.append({
                "Config": config, "Model": model_name, "Features": len(cols), **metrics,
                "Precision (weighted)": precision_score(y_test, y_pred, average="weighted"),
                "Training Time (s)": fit_time, "Prediction Time (s)": predict_time,
                "Total Time (s)": fit_time + predict_time,
                "Errors": errors, "Unavoidable Errors": ceiling["irreducible_errors"],
                "Errors Not Forced": errors - ceiling["irreducible_errors"],
                "Accuracy Ceiling": ceiling["accuracy_ceiling"],
            })
            pred = pd.DataFrame({"row_id": test_idx, "config": config, "model": model_name,
                                 "y_true": y_test.to_numpy(), "y_pred": y_pred, "p_attack": y_score})
            predictions.append(pred)

            labelled = pred.assign(label2=df["label2"].to_numpy()[test_idx],
                                   scenario=df["label_full"].to_numpy()[test_idx])
            for label2, g in labelled.groupby("label2"):
                wrong = g["y_true"] != g["y_pred"]
                error_rows.append({"Config": config, "Model": model_name, "label2": label2, "rows": len(g),
                                   "errors": int(wrong.sum()), "error_rate": wrong.mean(),
                                   "scenarios": g["scenario"].nunique(),
                                   "scenarios_with_errors": g.loc[wrong, "scenario"].nunique()})
            print(f"{config:24s} {model_name:13s} acc {metrics['Accuracy']:.4f} "
                  f"F1 {metrics['F1 (attack)']:.4f} fit {fit_time:.3f}s", flush=True)

    pd.DataFrame(rows).to_csv(RESULTS_DIR / "holdout_results.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS_DIR / "holdout_predictions.csv.gz", index=False)
    pd.DataFrame(error_rows).to_csv(RESULTS_DIR / "holdout_errors_by_category.csv", index=False)
    pd.DataFrame(ceilings).to_csv(RESULTS_DIR / "holdout_ceilings.csv", index=False)


if __name__ == "__main__":
    main()
