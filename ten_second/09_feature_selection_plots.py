"""Step 9: Feature selection figures from the saved CSV results (no training).

Outputs (figures/):
  fs10_subset_comparison.png   mean CV accuracy, F1 and training time per feature set
  fs10_selection_frequency.png how often each feature is in a fold's top 25 and top 15
  fs10_error_decomposition.png unavoidable vs. other errors
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES_DIR, RESULTS_DIR

BLUE, ORANGE, GREEN, GREY = "#2878B5", "#E58B30", "#39865C", "#8C8C8C"
CONFIGS = ["All 71", "Hybrid top-25", "Hybrid top-17", "Hybrid top-15", "Hybrid top-12", "Paper 13 (partial)"]


def subset_plot(summary):
    data = summary[summary["Scheme"] == "grouped"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5))
    x = np.arange(len(CONFIGS))
    for i, (model, color) in enumerate([("Random Forest", BLUE), ("LightGBM", ORANGE)]):
        part = data[data["Model"] == model].set_index("Config").loc[CONFIGS]
        for ax, metric in zip(axes[:2], ["Accuracy", "F1 (attack)"]):
            ax.bar(x + (i - 0.5) * 0.38, part[f"{metric} mean"] * 100, 0.38,
                   yerr=part[f"{metric} std"] * 100, capsize=3, color=color, label=model)
        axes[2].bar(x + (i - 0.5) * 0.38, part["Training Time (s) mean"], 0.38, color=color, label=model)
    for ax, title in zip(axes, ["Accuracy (%)", "Attack-class F1 (%)", "Mean training time (s)"]):
        ax.set_xticks(x)
        ax.set_xticklabels(CONFIGS, rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    for ax in axes[:2]:
        ax.set_ylim(94, 100)
    axes[0].legend(frameon=False, loc="lower left")
    fig.suptitle("10-s development set, grouped 10-fold CV (mean ± std across folds)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fs10_subset_comparison.png", dpi=200)
    plt.close(fig)


def frequency_plot():
    freq = pd.read_csv(RESULTS_DIR / "fs10_selection_frequency.csv")
    freq = freq[freq["in_top25"] > 0].sort_values(["in_top25", "in_top15", "Feature"], ascending=[True, True, False])
    fig, ax = plt.subplots(figsize=(9, max(5, 0.28 * len(freq))))
    y = np.arange(len(freq))
    ax.barh(y + 0.2, freq["in_top25"], 0.4, color=BLUE, label="in fold top 25")
    ax.barh(y - 0.2, freq["in_top15"], 0.4, color=ORANGE, label="in fold top 15")
    ax.set_yticks(y)
    ax.set_yticklabels(freq["Feature"].str.replace("network_", "", regex=False), fontsize=8)
    ax.set_xlabel("Number of folds (out of 10)")
    ax.set_title("Hybrid ranking stability across grouped folds (10-s data)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fs10_selection_frequency.png", dpi=200)
    plt.close(fig)


def error_plot(pooled):
    data = pooled[pooled["Scheme"] == "grouped"].copy()
    data["_order"] = data["Config"].map(CONFIGS.index)
    data = data.sort_values(["_order", "Model"])
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = []
    for i, (_, row) in enumerate(data.iterrows()):
        ax.bar(i, row["Unavoidable Errors"], color=GREY, label="Unavoidable (conflicting vectors)" if i == 0 else None)
        ax.bar(i, row["Reducible Errors"], bottom=row["Unavoidable Errors"], color=BLUE,
               label="Potentially reducible" if i == 0 else None)
        labels.append(f"{row['Config']}\n{row['Model']}")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Out-of-fold errors (23,934 development rows)")
    ax.set_title("Error decomposition, grouped 10-fold CV (10-s data)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fs10_error_decomposition.png", dpi=200)
    plt.close(fig)


def main():
    subset_plot(pd.read_csv(RESULTS_DIR / "fs10_subset_summary.csv"))
    frequency_plot()
    error_plot(pd.read_csv(RESULTS_DIR / "fs10_subset_pooled.csv"))
    print("Saved figures in", FIGURES_DIR)


if __name__ == "__main__":
    main()
