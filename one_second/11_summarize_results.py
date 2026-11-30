"""Step 11: Build the comparison tables used in the thesis from saved results.

This script only reads existing CSV files; no models are trained.

Inputs:  results/r4_cv_71_summary.csv
         results/r4_cv_feature_subsets_overall.csv
         results/r4_final_test_results.csv
         results/r4_memory_profile.csv
Outputs: results/r4_final_subset_comparison.csv
         results/r4_execution_time_comparison.csv
"""

import pandas as pd

from common import MODELS, N_SELECTED, RESULTS_DIR

N_ORIGINAL = 71


def subset_comparison():
    """Average CV performance and training time for 71 features and each subset."""
    baseline = pd.read_csv(RESULTS_DIR / "r4_cv_71_summary.csv")
    subsets = pd.read_csv(RESULTS_DIR / "r4_cv_feature_subsets_overall.csv")

    if len(baseline) != len(MODELS) or baseline["Model"].nunique() != len(MODELS):
        raise ValueError("r4_cv_71_summary.csv must contain all seven classifiers.")

    baseline_row = pd.DataFrame([{
        "Features": N_ORIGINAL,
        "Mean_F1_Across_7_Models": baseline["F1 Score mean"].mean(),
        "Mean_Accuracy_Across_7_Models": baseline["Accuracy mean"].mean(),
        "Mean_Fit_Seconds_Across_7_Models": baseline["Training Time (s) mean"].mean(),
    }])

    comparison = pd.concat([baseline_row, subsets], ignore_index=True)
    return comparison.sort_values("Features", ascending=False)


def execution_time_comparison():
    """Holdout training and prediction time of each classifier with 71 vs 25 features."""
    results = pd.read_csv(RESULTS_DIR / "r4_final_test_results.csv")
    individual = results[results["Type"] == "Individual"]

    full = individual[individual["Features"] == N_ORIGINAL].set_index("Model").loc[MODELS]
    reduced = individual[individual["Features"] == N_SELECTED].set_index("Model").loc[MODELS]

    comparison = pd.DataFrame({
        "Model": MODELS,
        "Training_71_s": full["Fit Time (s)"].values,
        "Training_25_s": reduced["Fit Time (s)"].values,
        "Testing_71_s": full["Predict Time (s)"].values,
        "Testing_25_s": reduced["Predict Time (s)"].values,
    })

    comparison["Training_Reduction_pct"] = (
        1 - comparison["Training_25_s"] / comparison["Training_71_s"]
    ) * 100
    comparison["Testing_Reduction_pct"] = (
        1 - comparison["Testing_25_s"] / comparison["Testing_71_s"]
    ) * 100

    comparison["Total_71_s"] = comparison["Training_71_s"] + comparison["Testing_71_s"]
    comparison["Total_25_s"] = comparison["Training_25_s"] + comparison["Testing_25_s"]
    return comparison


def print_key_findings(execution):
    """Print the headline LightGBM numbers reported in the thesis."""
    results = pd.read_csv(RESULTS_DIR / "r4_final_test_results.csv")
    memory = pd.read_csv(RESULTS_DIR / "r4_memory_profile.csv")

    lightgbm = results[(results["Model"] == "LightGBM") & (results["Type"] == "Individual")]
    lightgbm = lightgbm.set_index("Features")
    lightgbm_time = execution.set_index("Model").loc["LightGBM"]
    lightgbm_memory = memory[memory["Model"] == "LightGBM"].set_index("Features")["Peak RSS (MiB)"]

    memory_reduction = (1 - lightgbm_memory[N_SELECTED] / lightgbm_memory[N_ORIGINAL]) * 100

    print("\nKey findings (LightGBM, holdout test set):")
    print(f"  Feature reduction:          {(N_ORIGINAL - N_SELECTED) / N_ORIGINAL * 100:.2f}%")
    for count in [N_ORIGINAL, N_SELECTED]:
        print(
            f"  {count} features:  accuracy {lightgbm.loc[count, 'Accuracy'] * 100:.2f}%, "
            f"F1 {lightgbm.loc[count, 'F1 Score'] * 100:.2f}%"
        )
    print(f"  Training time reduction:    {lightgbm_time['Training_Reduction_pct']:.2f}%")
    print(f"  Prediction time reduction:  {lightgbm_time['Testing_Reduction_pct']:.2f}%")
    print(f"  Peak memory reduction:      {memory_reduction:.2f}%")


def main():
    subsets = subset_comparison()
    subsets.to_csv(RESULTS_DIR / "r4_final_subset_comparison.csv", index=False)

    display = subsets.copy()
    display["Mean_F1_Across_7_Models"] *= 100
    display["Mean_Accuracy_Across_7_Models"] *= 100
    print("Feature subset comparison (10-fold CV, mean of seven classifiers, %):")
    print(display.round(4).to_string(index=False))

    full = subsets[subsets["Features"] == N_ORIGINAL].iloc[0]
    reduced = subsets[subsets["Features"] == N_SELECTED].iloc[0]
    training_reduction = (
        1 - reduced["Mean_Fit_Seconds_Across_7_Models"] / full["Mean_Fit_Seconds_Across_7_Models"]
    ) * 100
    print(f"\n71 vs 25 features: mean training time reduction {training_reduction:.2f}%")
    print(
        "Accuracy decrease: "
        f"{(full['Mean_Accuracy_Across_7_Models'] - reduced['Mean_Accuracy_Across_7_Models']) * 100:.4f} pp"
    )
    print(
        "F1 decrease: "
        f"{(full['Mean_F1_Across_7_Models'] - reduced['Mean_F1_Across_7_Models']) * 100:.4f} pp"
    )

    execution = execution_time_comparison()
    execution.to_csv(RESULTS_DIR / "r4_execution_time_comparison.csv", index=False)
    print("\nExecution time comparison (holdout test set):")
    print(execution.round(4).to_string(index=False))

    print_key_findings(execution)


if __name__ == "__main__":
    main()
