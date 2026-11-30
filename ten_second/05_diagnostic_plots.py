"""Step 5: Diagnostic figures from the saved CSV results (no training).

Outputs (figures/):
  all_zero_share_1s_vs_10s.png    share of empty windows per category
  baseline_cv_comparison.png      mean CV results per window, split and model
  confusion_10s_grouped.png       out-of-fold confusion matrices (10 s, grouped)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from common import FIGURES_DIR, RESULTS_DIR

BLUE, ORANGE, GREEN, GREY = "#2878B5", "#E58B30", "#39865C", "#8C8C8C"


def all_zero_plot():
    data = pd.read_csv(RESULTS_DIR / "audit_all_zero_by_category.csv")
    table = data.pivot(index="label2", columns="dataset", values="all_zero_share") * 100
    table = table.sort_values("1-second (r4)", ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["1-second (r4)"], 0.4, color=BLUE, label="1-second windows")
    ax.bar(x + 0.2, table["10-second (r5)"], 0.4, color=ORANGE, label="10-second windows")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index, rotation=20)
    ax.set_ylabel("All-zero windows (%)")
    ax.set_title("Windows with no traffic and no logs (all 71 features = 0)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "all_zero_share_1s_vs_10s.png", dpi=200)
    plt.close(fig)


def baseline_plot():
    summary = pd.read_csv(RESULTS_DIR / "baseline_cv_summary.csv")
    summary["Setting"] = summary["Window"] + " / " + summary["Scheme"]
    metrics = ["Accuracy", "F1 (attack)", "F1 (weighted)"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, model in zip(axes, ["Random Forest", "LightGBM"]):
        part = summary[summary["Model"] == model].reset_index(drop=True)
        x = np.arange(len(part))
        for i, (metric, color) in enumerate(zip(metrics, [BLUE, ORANGE, GREEN])):
            ax.bar(x + (i - 1) * 0.27, part[f"{metric} mean"] * 100, 0.27,
                   yerr=part[f"{metric} std"] * 100, capsize=3, color=color, label=metric)
        ax.axhline(98.31, color=GREY, linestyle="--", linewidth=1)
        ax.text(len(part) - 0.5, 98.45, "Firouzi et al. RF (98.31%)", ha="right", fontsize=9, color=GREY)
        ax.set_xticks(x)
        ax.set_xticklabels(part["Setting"], rotation=15)
        ax.set_title(f"{model}: 10-fold development CV, 71 features")
        ax.set_ylim(85, 100.5)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Mean across folds (%)")
    axes[0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "baseline_cv_comparison.png", dpi=200)
    plt.close(fig)


def confusion_plot():
    pooled = pd.read_csv(RESULTS_DIR / "baseline_cv_pooled.csv")
    part = pooled[(pooled["Window"] == "10s") & (pooled["Scheme"] == "grouped")]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (_, row) in zip(axes, part.iterrows()):
        matrix = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=int)
        ConfusionMatrixDisplay(matrix, display_labels=["Benign", "Attack"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{row['Model']} (10 s, grouped, out-of-fold)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_10s_grouped.png", dpi=200)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    all_zero_plot()
    baseline_plot()
    confusion_plot()
    print("Saved figures in", FIGURES_DIR)


if __name__ == "__main__":
    main()
