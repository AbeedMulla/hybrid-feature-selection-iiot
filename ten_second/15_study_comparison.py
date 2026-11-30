"""Step 15: Comparison table with the published study (saved results only).

Published values come from Firouzi et al., Electronics 2025, 14, 4095
(https://doi.org/10.3390/electronics14204095), cited by section, table and
figure. Our values are read from the one-second and ten-second result files.
Run this after steps 12-14, because it reads their outputs.

Different kinds of measurement are kept apart:
- "Published": as reported in the paper
- "Holdout": a single evaluation on a test set
- "CV": mean ± std over 10 development folds

Output: results/study_comparison.csv
"""

import pandas as pd

from common import ONE_SECOND_RESULTS, RESULTS_DIR

NA = "Not reported"
NOT_MEASURED = "Not measured"
HYBRID = ("Hybrid rank aggregation (XGBoost gain + Mutual Information + Linear SVM-RFE, "
          "equal weights), ranked inside training folds")
PREP_R4 = "71 numerical features; list-type and identifier columns excluded; median imputation"
HOLDOUT_LABELS = {"All 71": "71 (all numerical)", "Final consensus top-25": "25 (hybrid, final consensus list)",
                  "Final consensus top-15": "15 (hybrid, final consensus list)",
                  "Paper 13 (partial)": "13 (Firouzi et al. numerical subset, partial)"}
CV_LABELS = {"All 71": "71 (all numerical)", "Hybrid top-25": "25 (hybrid, fold-specific lists)",
             "Hybrid top-15": "15 (hybrid, fold-specific lists)",
             "Paper 13 (partial)": "13 (Firouzi et al. numerical subset, partial)"}


def weighted_f1(tn, fp, fn, tp):
    n0, n1 = tn + fp, tp + fn
    f1_attack = 2 * tp / (2 * tp + fp + fn)
    f1_benign = 2 * tn / (2 * tn + fn + fp)
    return (f1_benign * n0 + f1_attack * n1) / (n0 + n1)


def row(**values):
    base = {"Binary F1 (%)": NA, "Weighted F1 (%)": NA, "Reported F1 (%)": "",
            "Training time": "", "Prediction time": "", "Total time": "", "Memory": NOT_MEASURED, "Notes": ""}
    return {**base, **values}


def paper_rows():
    common = dict(
        study="Firouzi et al. (2025), Table 8", measurement="Published",
        window="Not explicitly specified (Section 3.4 describes the benign evaluation subset as "
               "10 s slices; the window used for Table 8 is not stated)",
        approach="Binary (benign vs attack), Random Forest",
        preparation="List-type values vectorized and numerical features normalized (Section 5.1); "
                    "'remove redundancies' (Section 4, Figure 8); further details not given",
        strategy="Stratified 80/20 train/test split (Section 5.1, Figure 11); whether the split was "
                 "row-level or grouped is not stated",
    )
    out = []
    for features, selection, value in [
        ("Original set ('more than 80' features, Sections 4.3 and 4.8.1; Table 5 lists 84, of which 13 are list-type)", "None (all features)", "98.43"),
        ("17 (13 numerical + 4 list-type)", "Hierarchical information-driven selection "
         "(sparse group lasso, relevance-redundancy-synergy scores, NSGA-II)", "98.31"),
    ]:
        out.append(row(**{
            "Study / experiment": common["study"], "Measurement": common["measurement"],
            "Observation window": common["window"], "Features": features, "Feature selection": selection,
            "Classification": common["approach"], "Dataset preparation": common["preparation"],
            "Training / evaluation": common["strategy"], "Accuracy (%)": value,
            "Reported F1 (%)": f"{value} (averaging not stated; recall equals accuracy in Table 8, "
                               "which is consistent with support-weighted averaging - inferred, not confirmed)",
            "Training time": "Shown graphically only (Fig. 16)", "Prediction time": "Shown graphically only (Fig. 16)",
            "Memory": "Shown graphically only (Fig. 19)",
        }))
    return out


def r4_holdout_rows():
    results = pd.read_csv(ONE_SECOND_RESULTS / "r4_final_test_results.csv")
    memory = pd.read_csv(ONE_SECOND_RESULTS / "r4_memory_profile.csv").set_index(["Model", "Features"])
    rows = []
    chosen = results[(results["Type"] == "Individual") & results["Model"].isin(["LightGBM", "Random Forest"])]
    for _, r in chosen.iterrows():
        rows.append(row(**{
            "Study / experiment": "This thesis, r4 (1-s data)", "Measurement": "Holdout (re-used test split)",
            "Observation window": "1 s (non-overlapping)", "Features": str(r["Features"]),
            "Feature selection": "None (all features)" if r["Features"] == 71 else HYBRID,
            "Classification": f"Binary, {r['Model']} (r4 settings)", "Dataset preparation": PREP_R4,
            "Training / evaluation": "Stratified row-level 60/20/20 split; trained on the 80% development set "
                                     "and evaluated on the 20% test split, which had also been examined in the "
                                     "earlier r3 experiments (re-used holdout, not a never-inspected test set)",
            "Accuracy (%)": f"{r['Accuracy'] * 100:.2f}", "Binary F1 (%)": f"{r['F1 Score'] * 100:.2f}",
            "Weighted F1 (%)": f"{weighted_f1(r['TN'], r['FP'], r['FN'], r['TP']) * 100:.2f}",
            "Training time": f"{r['Fit Time (s)']:.3f} s (181,752 rows)",
            "Prediction time": f"{r['Predict Time (s)']:.3f} s (45,439 rows)",
            "Total time": f"{r['Fit Time (s)'] + r['Predict Time (s)']:.3f} s",
            "Memory": f"{memory.loc[(r['Model'], r['Features']), 'Peak RSS (MiB)']:.2f} MiB peak RSS "
                      "(separate run; process loads the 1-s dataset, 227,191 rows)",
            "Notes": "Single run. Absolute memory is not comparable with r5 (different dataset size).",
        }))
    return rows


def cv_rows(table, study, window, preparation, strategy, features, selection, acc, f1, wf1, fit, pred, notes=lambda r: ""):
    rows = []
    for _, r in table.iterrows():
        rows.append(row(**{
            "Study / experiment": study, "Measurement": "CV (mean ± std, 10 folds)",
            "Observation window": window, "Features": features(r), "Feature selection": selection(r),
            "Classification": f"Binary, {r['Model']} (r4 settings)", "Dataset preparation": preparation,
            "Training / evaluation": strategy,
            "Accuracy (%)": f"{r[acc + ' mean'] * 100:.2f} ± {r[acc + ' std'] * 100:.2f}",
            "Binary F1 (%)": f"{r[f1 + ' mean'] * 100:.2f} ± {r[f1 + ' std'] * 100:.2f}",
            "Weighted F1 (%)": f"{r[wf1 + ' mean'] * 100:.2f} ± {r[wf1 + ' std'] * 100:.2f}",
            "Training time": f"{r[fit + ' mean']:.3f} s per fold", "Prediction time": f"{r[pred + ' mean']:.4f} s per fold",
            "Total time": f"{r[fit + ' mean'] + r[pred + ' mean']:.3f} s per fold",
            "Notes": notes(r),
        }))
    return rows


def r5_holdout_rows():
    results = pd.read_csv(RESULTS_DIR / "holdout_results.csv")
    memory = pd.read_csv(RESULTS_DIR / "holdout_memory_profile.csv").set_index(["Config", "Model"])
    rows = []
    for _, r in results.iterrows():
        rows.append(row(**{
            "Study / experiment": "r5 (10-s data)", "Measurement": "Holdout (single evaluation)",
            "Observation window": "10 s (attack windows overlap by 5 s)", "Features": HOLDOUT_LABELS[r["Config"]],
            "Feature selection": ("None (all features)" if r["Config"] == "All 71" else
                                  "Firouzi et al. 17-feature subset, numerical part only (partial comparison)"
                                  if r["Config"].startswith("Paper") else HYBRID + "; final consensus list"),
            "Classification": f"Binary, {r['Model']} (r4 settings)",
            "Dataset preparation": "r4 procedure applied to the official 10-s files (71 numerical features)",
            "Training / evaluation": "Grouped split (whole attack scenarios / 2-min benign blocks); trained on "
                                     "the 80% development set; configurations frozen before a single "
                                     "evaluation on the 20% holdout",
            "Accuracy (%)": f"{r['Accuracy'] * 100:.2f}", "Binary F1 (%)": f"{r['F1 (attack)'] * 100:.2f}",
            "Weighted F1 (%)": f"{r['F1 (weighted)'] * 100:.2f}",
            "Training time": f"{r['Training Time (s)']:.3f} s (23,934 rows)",
            "Prediction time": f"{r['Prediction Time (s)']:.4f} s (6,096 rows)",
            "Total time": f"{r['Total Time (s)']:.3f} s",
            "Memory": f"{memory.loc[(r['Config'], r['Model']), 'Peak RSS (MiB)']:.2f} MiB peak RSS "
                      "(separate run; process loads the 10-s dataset, 30,030 rows)",
            "Notes": "Single run. Prediction-time and memory differences between configurations are within "
                     "run-to-run variation; absolute memory is not comparable with r4.",
        }))
    return rows


def main():
    rows = paper_rows() + r4_holdout_rows()

    r4cv = pd.read_csv(RESULTS_DIR / "r4_1s_reference_cv.csv")
    rows += cv_rows(r4cv, "This thesis, r4 (1-s data)", "1 s (non-overlapping)", PREP_R4,
                    "Row-level stratified 10-fold CV on the r4 development set",
                    lambda r: str(r["Features"]), lambda r: "None (all features)" if r["Features"] == 71 else HYBRID,
                    "Accuracy", "F1 Score", "F1 (weighted)", "Training Time (s)", "Prediction Time (s)")

    r5cv = pd.read_csv(RESULTS_DIR / "fs10_subset_summary.csv")
    r5cv = r5cv[(r5cv["Scheme"] == "grouped") &
                r5cv["Config"].isin(["All 71", "Hybrid top-25", "Hybrid top-15", "Paper 13 (partial)"])]
    rows += cv_rows(r5cv, "r5 (10-s data)", "10 s (attack windows overlap by 5 s)",
                    "r4 procedure applied to the official 10-s files (71 numerical features)",
                    "Grouped 10-fold CV on the development set (primary)",
                    lambda r: CV_LABELS[r["Config"]],
                    lambda r: ("None (all features)" if r["Config"] == "All 71" else
                               "Firouzi et al. 17-feature subset, numerical part only (partial comparison)"
                               if r["Config"].startswith("Paper") else HYBRID + "; fold-specific top-k"),
                    "Accuracy", "F1 (attack)", "F1 (weighted)", "Training Time (s)", "Prediction Time (s)")

    pooled = pd.read_csv(RESULTS_DIR / "cv_mean_vs_pooled.csv").set_index(["Scheme", "Config", "Model"])
    session = pd.read_csv(RESULTS_DIR / "fs10_subset_summary.csv")
    session = session[(session["Scheme"] == "session") & session["Config"].isin(["All 71", "Hybrid top-25"])]
    rows += cv_rows(session, "r5 (10-s data), robustness check", "10 s (attack windows overlap by 5 s)",
                    "r4 procedure applied to the official 10-s files (71 numerical features)",
                    "Session-grouped 10-fold CV (attack category + capture date) on the development set",
                    lambda r: CV_LABELS[r["Config"]],
                    lambda r: "None (all features)" if r["Config"] == "All 71" else HYBRID + "; fold-specific top-k",
                    "Accuracy", "F1 (attack)", "F1 (weighted)", "Training Time (s)", "Prediction Time (s)",
                    notes=lambda r: "Pooled over all out-of-fold predictions: accuracy "
                                    f"{pooled.loc[('session', r['Config'], r['Model']), 'Accuracy pooled'] * 100:.2f}%, "
                                    f"binary F1 {pooled.loc[('session', r['Config'], r['Model']), 'F1 (attack) pooled'] * 100:.2f}% "
                                    "(fold sizes are unequal; one fold holds 22% of the rows)")

    base = pd.read_csv(RESULTS_DIR / "baseline_cv_summary.csv")
    base = base[(base["Window"] == "10s") & (base["Scheme"] == "row-level")]
    rows += cv_rows(base, "r5 (10-s data), secondary benchmark", "10 s (attack windows overlap by 5 s)",
                    "r4 procedure applied to the official 10-s files (71 numerical features)",
                    "Row-level 10-fold CV on the development set; overlapping windows can fall in both "
                    "training and validation folds (temporal leakage)",
                    lambda r: "71", lambda r: "None (all features)",
                    "Accuracy", "F1 (attack)", "F1 (weighted)", "Training Time (s)", "Prediction Time (s)")

    rows += r5_holdout_rows()

    columns = ["Study / experiment", "Measurement", "Observation window", "Features", "Feature selection",
               "Classification", "Dataset preparation", "Training / evaluation", "Accuracy (%)",
               "Binary F1 (%)", "Weighted F1 (%)", "Reported F1 (%)", "Training time", "Prediction time",
               "Total time", "Memory", "Notes"]
    table = pd.DataFrame(rows)[columns]
    table.to_csv(RESULTS_DIR / "study_comparison.csv", index=False)
    print(table[["Study / experiment", "Measurement", "Features", "Classification",
                 "Accuracy (%)", "Binary F1 (%)", "Weighted F1 (%)", "Memory"]].to_string(index=False))


if __name__ == "__main__":
    main()
