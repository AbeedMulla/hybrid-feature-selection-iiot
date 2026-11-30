"""Step 6: Check how sensitive the CV results are to a coarser grouping.

Variants of the same attack can run back to back on the same device (for
example, SYN floods on ports 22 and 443 on edge1, 24 seconds apart), so a
scenario-level split can put them on different sides. Here attacks are grouped
into "sessions" (attack category + capture date), which keeps such variants
together. Benign blocks and model settings are unchanged. Development data only.

Output: results/split_sensitivity_session_cv.csv
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import N_FOLDS, PREPARED_10S, RANDOM_STATE, RESULTS_DIR, SPLITS_10S, all_metrics, create_pipeline, load_dataset


def main():
    df, X, y = load_dataset(PREPARED_10S)
    splits = np.load(SPLITS_10S, allow_pickle=True)
    dev_idx = splits["dev_idx"]

    date = pd.to_datetime(df["timestamp_start"]).dt.date.astype(str)
    session = np.where(df["target"] == 1, df["label2"] + "_" + date, splits["groups"])
    dev = df.iloc[dev_idx]
    print("attack sessions in development:", len(set(session[dev_idx][dev["target"] == 1])))

    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    X_dev, y_dev = X.iloc[dev_idx].reset_index(drop=True), y.to_numpy()[dev_idx]
    rows = []
    for model_name in ["Random Forest", "LightGBM"]:
        for k, (train, val) in enumerate(cv.split(X_dev, dev["label2"], session[dev_idx]), start=1):
            pipeline = create_pipeline(model_name)
            start = perf_counter()
            pipeline.fit(X_dev.iloc[train], y_dev[train])
            fit_time = perf_counter() - start
            y_pred = pipeline.predict(X_dev.iloc[val])
            y_score = pipeline.predict_proba(X_dev.iloc[val])[:, 1]
            rows.append({"Model": model_name, "Fold": k, "val_rows": len(val),
                         "val_attack_share": y_dev[val].mean(),
                         **all_metrics(y_dev[val], y_pred, y_score), "Training Time (s)": fit_time})

    result = pd.DataFrame(rows)
    result.to_csv(RESULTS_DIR / "split_sensitivity_session_cv.csv", index=False)
    cols = ["Accuracy", "Recall (attack)", "F1 (attack)", "F1 (weighted)"]
    print(result.groupby("Model")[cols].agg(["mean", "std"]).mul(100).round(2).to_string())


if __name__ == "__main__":
    main()
