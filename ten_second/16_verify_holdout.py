"""Step 16: Independent checks of the holdout results (no training).

Recalculates every holdout metric from the saved predictions with simple
confusion-matrix arithmetic (not common.all_metrics), and checks the frozen
configuration, split file, accuracy ceilings, efficiency table and comparison
table. Needs the prediction file from step 12, which is not included in the
repository.

Output: results/holdout_verification.txt (every line should start with OK)
"""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import PREPARED_10S, RESULTS_DIR, SPLITS_10S, load_dataset

checks = []


def check(name, condition):
    checks.append(f"{'OK  ' if condition else 'FAIL'} {name}")


def main():
    frozen = json.loads((RESULTS_DIR / "frozen_configuration.json").read_text())
    check("split file hash equals frozen hash",
          hashlib.sha256(SPLITS_10S.read_bytes()).hexdigest() == frozen["split_file_sha256"])
    for k in [25, 15]:
        listed = pd.read_csv(RESULTS_DIR / f"fs10_final_{k}_features.csv")["Feature"].tolist()
        check(f"frozen top-{k} list equals fs10_final_{k}_features.csv",
              listed == frozen["configurations"][f"Final consensus top-{k}"])

    df, X, y = load_dataset(PREPARED_10S)
    splits = np.load(SPLITS_10S, allow_pickle=True)
    test_idx = splits["test_idx"]
    preds = pd.read_csv(RESULTS_DIR / "holdout_predictions.csv.gz")
    results = pd.read_csv(RESULTS_DIR / "holdout_results.csv")

    for (config, model), g in preds.groupby(["config", "model"]):
        r = results[(results["Config"] == config) & (results["Model"] == model)].iloc[0]
        label = f"{config} / {model}"
        check(f"{label}: predictions cover each holdout row exactly once",
              len(g) == len(test_idx) and set(g["row_id"]) == set(test_idx))
        check(f"{label}: y_true matches dataset", (g["y_true"].to_numpy() == y.to_numpy()[g["row_id"]]).all())

        t, p = g["y_true"].to_numpy(), g["y_pred"].to_numpy()
        tp, tn = int(((t == 1) & (p == 1)).sum()), int(((t == 0) & (p == 0)).sum())
        fp, fn = int(((t == 0) & (p == 1)).sum()), int(((t == 1) & (p == 0)).sum())
        n0, n1, n = tn + fp, tp + fn, len(t)
        prec1, rec1 = tp / (tp + fp), tp / (tp + fn)
        prec0, rec0 = tn / (tn + fn), tn / (tn + fp)
        f1_1, f1_0 = 2 * prec1 * rec1 / (prec1 + rec1), 2 * prec0 * rec0 / (prec0 + rec0)
        expected = {
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Accuracy": (tp + tn) / n, "Precision (attack)": prec1, "Recall (attack)": rec1, "F1 (attack)": f1_1,
            "F1 (weighted)": (f1_0 * n0 + f1_1 * n1) / n, "F1 (macro)": (f1_0 + f1_1) / 2,
            "Precision (weighted)": (prec0 * n0 + prec1 * n1) / n,
            "ROC-AUC": roc_auc_score(t, g["p_attack"]),
        }
        worst = max(abs(float(r[k]) - v) for k, v in expected.items())
        check(f"{label}: all metrics and confusion counts recomputed (max diff {worst:.1e})", worst < 1e-12)
        check(f"{label}: total time = training + prediction",
              abs(r["Total Time (s)"] - r["Training Time (s)"] - r["Prediction Time (s)"]) < 1e-12)

        cols = list(X.columns) if config == "All 71" else frozen["configurations"][config]
        _, inverse = np.unique(X.iloc[test_idx][cols].to_numpy(), axis=0, return_inverse=True)
        counts = pd.crosstab(inverse.ravel(), y.to_numpy()[test_idx])
        floor = int(counts.min(axis=1).sum())
        check(f"{label}: unavoidable errors ({floor}) and ceiling recomputed",
              floor == r["Unavoidable Errors"] and abs(r["Accuracy Ceiling"] - (1 - floor / n)) < 1e-12
              and r["Errors"] >= floor)

    eff = pd.read_csv(RESULTS_DIR / "holdout_efficiency.csv")
    mem = pd.read_csv(RESULTS_DIR / "holdout_memory_profile.csv")
    ok = True
    for _, e in eff.iterrows():
        base_r = results[(results["Config"] == "All 71") & (results["Model"] == e["Model"])].iloc[0]
        base_m = mem[(mem["Config"] == "All 71") & (mem["Model"] == e["Model"])].iloc[0]
        own_m = mem[(mem["Config"] == e["Config"]) & (mem["Model"] == e["Model"])].iloc[0]
        ok &= abs(e["Training Time reduction (%)"] - (1 - e["Training Time (s)"] / base_r["Training Time (s)"]) * 100) < 1e-9
        ok &= abs(e["Total Time reduction (%)"] - (1 - e["Total Time (s)"] / base_r["Total Time (s)"]) * 100) < 1e-9
        ok &= abs(e["Prediction Time reduction (%)"] - (1 - e["Prediction Time (s)"] / base_r["Prediction Time (s)"]) * 100) < 1e-9
        ok &= abs(e["Peak RSS reduction (%)"] - (1 - own_m["Peak RSS (MiB)"] / base_m["Peak RSS (MiB)"]) * 100) < 1e-9
    check("efficiency reductions recomputed", ok)

    comparison = pd.read_csv(RESULTS_DIR / "study_comparison.csv")
    holdout_rows = comparison[comparison["Measurement"] == "Holdout (single evaluation)"]
    ok = len(holdout_rows) == len(results)
    for _, r in results.iterrows():
        match = holdout_rows[holdout_rows["Classification"].str.contains(r["Model"])
                             & holdout_rows["Features"].str.startswith(f"{r['Features']} (")]
        ok &= (len(match) == 1 and match.iloc[0]["Accuracy (%)"] == f"{r['Accuracy'] * 100:.2f}"
               and match.iloc[0]["Binary F1 (%)"] == f"{r['F1 (attack)'] * 100:.2f}"
               and match.iloc[0]["Weighted F1 (%)"] == f"{r['F1 (weighted)'] * 100:.2f}")
    check("study_comparison.csv holdout rows (accuracy, binary F1, weighted F1) match holdout_results.csv", ok)
    r4_rows = comparison[comparison["Measurement"] == "Holdout (re-used test split)"]
    check("r4 rows describe the test split as re-used, not single-use",
          len(r4_rows) == 4 and r4_rows["Training / evaluation"].str.contains("re-used holdout").all())
    check("paper rows do not claim a confirmed averaging or window",
          (comparison[comparison["Measurement"] == "Published"]["Binary F1 (%)"] == "Not reported").all()
          and comparison[comparison["Measurement"] == "Published"]["Observation window"]
          .str.startswith("Not explicitly specified").all())

    text = "\n".join(checks)
    (RESULTS_DIR / "holdout_verification.txt").write_text(text + "\n")
    print(text)
    print(f"\n{sum(c.startswith('OK') for c in checks)} / {len(checks)} checks passed")


if __name__ == "__main__":
    main()
