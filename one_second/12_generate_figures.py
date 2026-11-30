"""Step 12: Generate the eleven thesis figures from the saved CSV results.

No models are trained. Each figure is saved as PNG (300 dpi) and PDF.

Usage:
    python 12_generate_figures.py                     # writes to figures/
    python 12_generate_figures.py --output-dir DIR    # writes to another folder
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib_venn import venn3
from sklearn.metrics import ConfusionMatrixDisplay

from common import FIGURES_DIR, MODELS, RESULTS_DIR
from feature_ranking import top_k_features

BLUE = "#2878B5"
ORANGE = "#E58B30"
GREEN = "#39865C"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 14,
    "font.weight": "bold",
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.labelsize": 16,
    "axes.labelweight": "bold",
    "xtick.labelsize": 13,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
})


def save_figure(fig, output_dir, filename):
    fig.tight_layout()
    for extension in ["png", "pdf"]:
        options = {"dpi": 300} if extension == "png" else {}
        fig.savefig(
            output_dir / f"{filename}.{extension}",
            bbox_inches="tight",
            pad_inches=0.15,
            **options,
        )
    plt.close(fig)
    print(f"Generated: {filename}")


def bottom_legend(ax, offset, **options):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, offset), ncol=2, frameon=False, **options)


def label_bars(ax, bars, number_format, fontsize, padding=5):
    ax.bar_label(bars, fmt=number_format, padding=padding, fontsize=fontsize, fontweight="bold")


def grouped_comparison(values_71, values_25, title, xlabel, output_dir, filename,
                       number_format="%.3f"):
    """Horizontal grouped bars comparing 71 and 25 features for each classifier."""
    values_71 = np.asarray(values_71, dtype=float)
    values_25 = np.asarray(values_25, dtype=float)
    y = np.arange(len(MODELS))

    fig, ax = plt.subplots(figsize=(11, 7))
    bars_71 = ax.barh(y - 0.20, values_71, height=0.36, color=BLUE, label="71 features")
    bars_25 = ax.barh(y + 0.20, values_25, height=0.36, color=ORANGE, label="25 features")
    for bars in [bars_71, bars_25]:
        label_bars(ax, bars, number_format, fontsize=12)

    ax.set_yticks(y)
    ax.set_yticklabels(MODELS)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values_71.max(), values_25.max()) * 1.22)
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=18)
    bottom_legend(ax, -0.12)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, filename)


def f1_71_vs_25(test_results, output_dir):
    """Holdout F1 score of each classifier with 71 vs 25 features."""
    individual = test_results[test_results["Type"] == "Individual"]
    baseline = individual[individual["Configuration"] == "71 features"].set_index("Model")
    reduced = individual[individual["Configuration"] == "25 features"].set_index("Model")

    model_order = baseline["F1 Score"].sort_values(ascending=False).index.tolist()
    baseline_f1 = baseline.loc[model_order, "F1 Score"].to_numpy() * 100
    reduced_f1 = reduced.loc[model_order, "F1 Score"].to_numpy() * 100
    y = np.arange(len(model_order))

    fig, ax = plt.subplots(figsize=(11, 7))
    bars_71 = ax.barh(y - 0.20, baseline_f1, height=0.36, color=BLUE, label="71 features")
    bars_25 = ax.barh(y + 0.20, reduced_f1, height=0.36, color=ORANGE, label="25 features")
    label_bars(ax, bars_71, "%.2f", fontsize=12)
    label_bars(ax, bars_25, "%.2f", fontsize=12)

    ax.set_yticks(y)
    ax.set_yticklabels(model_order)
    ax.invert_yaxis()
    ax.set_xlim(80, 98)
    ax.set_xlabel("F1 Score (%) — Axis starts at 80%")
    ax.set_title("Final Holdout F1 Score: 71 vs. 25 Features", pad=18)
    bottom_legend(ax, -0.12)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, "f1_71_vs_25")


def individual_vs_voting(test_results, output_dir):
    """Holdout F1 score of the 25-feature classifiers and voting ensembles."""
    selected = test_results[test_results["Configuration"] == "25 features"].copy()
    selected["F1 Percent"] = selected["F1 Score"] * 100
    selected = selected.sort_values("F1 Percent", ascending=False)
    colors = [BLUE if kind == "Individual" else GREEN for kind in selected["Type"]]

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(selected["Model"], selected["F1 Percent"], color=colors, height=0.65)
    label_bars(ax, bars, "%.2f%%", fontsize=13)

    ax.invert_yaxis()
    ax.set_xlim(80, 98)
    ax.set_xlabel("F1 Score (%) — Axis starts at 80%")
    ax.set_title("Individual Classifiers vs. Majority Voting", pad=18)
    bottom_legend(
        ax, -0.10,
        handles=[
            Patch(color=BLUE, label="Individual classifier"),
            Patch(color=GREEN, label="Majority voting"),
        ],
    )
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, "f1_comparison_zoomed")


def feature_overlap_venn(ranking, output_dir):
    """Overlap of the top-20 features chosen by each method."""
    ranking = ranking.set_index("Feature")
    xgb = top_k_features(ranking, "XGB Rank")
    mi = top_k_features(ranking, "MI Rank")
    rfe = top_k_features(ranking, "RFE Rank")

    # Region sizes in matplotlib-venn order: (Abc, aBc, ABc, abC, AbC, aBC, ABC)
    subsets = (
        len(xgb - mi - rfe),
        len(mi - xgb - rfe),
        len((xgb & mi) - rfe),
        len(rfe - xgb - mi),
        len((xgb & rfe) - mi),
        len((mi & rfe) - xgb),
        len(xgb & mi & rfe),
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    venn = venn3(
        subsets=subsets,
        set_labels=("XGBoost", "Mutual Information", "Linear SVM-RFE"),
        set_colors=(BLUE, ORANGE, GREEN),
        alpha=0.45,
        ax=ax,
    )
    for label in venn.set_labels:
        if label is not None:
            label.set_fontsize(15)
            label.set_fontweight("bold")
    for label in venn.subset_labels:
        if label is not None:
            label.set_fontsize(20)
            label.set_fontweight("bold")

    ax.set_title("Top 20 Feature Selection Overlap", pad=20)
    save_figure(fig, output_dir, "three_method_venn")


def combined_top25(ranking, output_dir):
    """Consensus scores of the 25 best features in the initial ranking."""
    top25 = ranking.sort_values("Combined Position").head(25).copy()
    # Remove the common prefix for readability
    top25["Display Feature"] = top25["Feature"].str.replace("network_", "", regex=False)

    fig, ax = plt.subplots(figsize=(12, 12))
    bars = ax.barh(top25["Display Feature"], top25["Consensus Score"], color=BLUE, height=0.68)
    label_bars(ax, bars, "%.3f", fontsize=12)

    ax.invert_yaxis()
    ax.set_xlim(0, 1.10)
    ax.set_xlabel("Combined Consensus Score")
    ax.set_ylabel("Network Feature")
    ax.set_title("Top 25 Features: Initial Combined Ranking", pad=18)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, "combined_top25")


def subset_performance(subsets, output_dir):
    """Mean CV accuracy and F1 score for 71 features and each subset."""
    x = np.arange(len(subsets))
    accuracy = subsets["Mean_Accuracy_Across_7_Models"] * 100
    f1 = subsets["Mean_F1_Across_7_Models"] * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(x, accuracy, marker="o", markersize=9, linewidth=2.8, color=BLUE, label="Mean Accuracy")
    ax.plot(x, f1, marker="s", markersize=9, linewidth=2.8, color=ORANGE, label="Mean F1 Score")

    for values, offset in [(accuracy, 12), (f1, -20)]:
        for i, value in enumerate(values):
            ax.annotate(
                f"{value:.2f}",
                (i, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                fontsize=12,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(subsets["Features"].astype(str))
    ax.set_ylim(89, 94)
    ax.set_xlabel("Number of Features")
    ax.set_ylabel("Mean CV Performance (%)")
    ax.set_title("Feature Subset Performance Comparison", pad=18)
    bottom_legend(ax, -0.14)
    ax.grid(axis="y", alpha=0.20)
    save_figure(fig, output_dir, "r4_final_subset_performance")


def subset_training_time(subsets, output_dir):
    """Mean CV training time for 71 features and each subset."""
    colors = [
        BLUE if n == 71 else ORANGE if n == 25 else GREEN
        for n in subsets["Features"]
    ]
    training_time = subsets["Mean_Fit_Seconds_Across_7_Models"]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(subsets["Features"].astype(str), training_time, color=colors, width=0.60)
    label_bars(ax, bars, "%.3f", fontsize=14, padding=6)

    ax.set_ylim(0, training_time.max() * 1.18)
    ax.set_xlabel("Number of Features")
    ax.set_ylabel("Mean Training Time (s)")
    ax.set_title("Training Time Across Feature Subsets", pad=18)
    ax.grid(axis="y", alpha=0.20)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, "r4_final_subset_training_time")


def lightgbm_confusion_matrices(test_results, output_dir):
    """Holdout confusion matrices of LightGBM with 71 and 25 features."""
    lightgbm = test_results[
        (test_results["Model"] == "LightGBM") & (test_results["Type"] == "Individual")
    ]
    # Same colour scale for both matrices
    vmax = lightgbm[["TN", "FP", "FN", "TP"]].max().max()

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, count in zip(axes, [71, 25]):
        row = lightgbm[lightgbm["Features"] == count].iloc[0]
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=int)

        display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=["Benign", "Attack"])
        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False,
            values_format="d",
            im_kw={"vmin": 0, "vmax": vmax},
        )
        for value in display.text_.ravel():
            value.set_fontsize(24)
            value.set_fontweight("bold")

        ax.set_title(f"LightGBM — {count} Features", fontsize=18, fontweight="bold", pad=15)
        ax.set_xlabel("Predicted Class", fontsize=16, fontweight="bold")
        ax.set_ylabel("Actual Class", fontsize=16, fontweight="bold")
        ax.tick_params(axis="both", labelsize=14)

    save_figure(fig, output_dir, "r4_lightgbm_confusion_comparison")


def feature_selection_timing(timing, output_dir):
    """Mean execution time of each feature selection step per fold."""
    operations = ["Median Imputation", "XGBoost", "Mutual Information", "RFE", "Rank Aggregation"]
    timing = timing.set_index("Operation").loc[operations].reset_index()

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(
        timing["Operation"],
        timing["Mean_Time_s"],
        color=[BLUE, BLUE, ORANGE, GREEN, BLUE],
        height=0.58,
    )
    label_bars(ax, bars, "%.3f s", fontsize=14, padding=6)

    ax.invert_yaxis()
    ax.set_xlim(0, timing["Mean_Time_s"].max() * 1.25)
    ax.set_xlabel("Mean Execution Time (s)")
    ax.set_title("Feature Selection Execution Time", pad=18)
    ax.grid(axis="x", alpha=0.20)
    ax.set_axisbelow(True)
    save_figure(fig, output_dir, "r4_feature_selection_timing")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=FIGURES_DIR)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    test_results = pd.read_csv(RESULTS_DIR / "r4_final_test_results.csv")
    ranking = pd.read_csv(RESULTS_DIR / "r4_combined_feature_rankings.csv")

    subsets = pd.read_csv(RESULTS_DIR / "r4_final_subset_comparison.csv")
    subsets = subsets.sort_values("Features", ascending=False)
    if set(subsets["Features"]) != {71, 25, 20, 16, 15, 10, 8}:
        raise ValueError("Unexpected feature counts in r4_final_subset_comparison.csv.")

    timing = pd.read_csv(RESULTS_DIR / "r4_feature_selection_timing_summary.csv")
    execution = pd.read_csv(RESULTS_DIR / "r4_execution_time_comparison.csv")
    execution = execution.set_index("Model").loc[MODELS]
    memory = pd.read_csv(RESULTS_DIR / "r4_memory_profile.csv")
    memory = memory.pivot(index="Model", columns="Features", values="Peak RSS (MiB)").loc[MODELS]

    feature_overlap_venn(ranking, output_dir)                 # Figure 5.1
    combined_top25(ranking, output_dir)                       # Figure 5.2
    subset_performance(subsets, output_dir)                   # Figure 5.3
    subset_training_time(subsets, output_dir)                 # Figure 5.4
    f1_71_vs_25(test_results, output_dir)                     # Figure 5.5
    individual_vs_voting(test_results, output_dir)            # Figure 5.6
    lightgbm_confusion_matrices(test_results, output_dir)     # Figure 5.7
    feature_selection_timing(timing, output_dir)              # Figure 5.8

    grouped_comparison(                                       # Figure 5.9
        execution["Training_71_s"], execution["Training_25_s"],
        "Model Training Time Comparison", "Training Time (s)",
        output_dir, "r4_training_time_comparison",
    )
    grouped_comparison(                                       # Figure 5.10
        execution["Testing_71_s"], execution["Testing_25_s"],
        "Model Prediction Time Comparison", "Batch Prediction Time (s)",
        output_dir, "r4_testing_time_comparison",
    )
    grouped_comparison(                                       # Figure 5.11
        memory[71], memory[25],
        "Peak Process Memory Comparison", "Peak Resident Set Size (MiB)",
        output_dir, "memory_comparison", number_format="%.2f",
    )

    print(f"\nAll figures saved in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
