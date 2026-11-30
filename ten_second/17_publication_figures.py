"""Step 17: Thesis figures for the 10-second results (saved CSV files only).

Uses the same style as one_second/12_generate_figures.py and saves each figure
as a 300 dpi PNG and a PDF in figures/publication/.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from common import FIGURES_DIR, ONE_SECOND_RESULTS, RESULTS_DIR

OUT = FIGURES_DIR / "publication"
BLUE, ORANGE, GREEN, GREY = "#2878B5", "#E58B30", "#39865C", "#7F7F7F"
CONFIGS = ["All 71", "Final consensus top-25", "Final consensus top-15", "Paper 13 (partial)"]
SHORT = {"All 71": "71 features", "Final consensus top-25": "25 features (hybrid)",
         "Final consensus top-15": "15 features (hybrid)", "Paper 13 (partial)": "13 features\n(Firouzi et al., partial)"}
MODELS = [("LightGBM", BLUE), ("Random Forest", ORANGE)]
CATEGORY_NAMES = {"benign": "Benign", "bruteforce": "Brute force", "ddos": "DDoS", "dos": "DoS",
                  "malware": "Malware", "mitm": "MITM", "recon": "Recon", "web": "Web"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14, "font.weight": "bold",
    "axes.titlesize": 19, "axes.titleweight": "bold", "axes.labelsize": 16, "axes.labelweight": "bold",
    "xtick.labelsize": 13, "ytick.labelsize": 14, "legend.fontsize": 13,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 300,
})


def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.15, **({"dpi": 300} if ext == "png" else {}))
    plt.close(fig)
    print("Generated:", name)


def legend_below(ax, offset=-0.14, **kw):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, offset), ncol=2, frameon=False, **kw)


def grouped_bars(ax, values, fmt, xlim=None):
    """Horizontal grouped bars. values maps each model to one value per configuration."""
    y = np.arange(len(CONFIGS))
    for i, (model, color) in enumerate(MODELS):
        bars = ax.barh(y + (i - 0.5) * 0.38, values[model], height=0.36, color=color, label=model)
        ax.bar_label(bars, fmt=fmt, padding=5, fontsize=12, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[c] for c in CONFIGS])
    ax.invert_yaxis()
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)


def holdout_performance(results):
    for metric, name, label in [("Accuracy", "r5_holdout_accuracy", "Accuracy (%)"),
                                ("F1 (attack)", "r5_holdout_f1", "Binary F1 Score (%)")]:
        fig, ax = plt.subplots(figsize=(12, 7))
        values = {m: [results[(results.Config == c) & (results.Model == m)][metric].iloc[0] * 100 for c in CONFIGS]
                  for m, _ in MODELS}
        grouped_bars(ax, values, "%.2f", xlim=(95, 100.6))
        ax.set_xlabel(f"{label} — Axis starts at 95%")
        ax.set_title(f"10-s Holdout {label.split(' (')[0]}", pad=18)
        legend_below(ax, -0.12)
        save(fig, name)


def holdout_efficiency(eff, memory):
    for column, name, title, label, fmt in [
        ("Training Time (s)", "r5_holdout_training_time", "Model Training Time (10-s Holdout Run)", "Training Time (s)", "%.3f"),
        ("Prediction Time (s)", "r5_holdout_prediction_time", "Model Prediction Time (10-s Holdout Run)",
         "Batch Prediction Time (s), 6,096 windows", "%.4f"),
    ]:
        fig, ax = plt.subplots(figsize=(12, 7))
        values = {m: [eff[(eff.Config == c) & (eff.Model == m)][column].iloc[0] for c in CONFIGS] for m, _ in MODELS}
        top = max(max(v) for v in values.values())
        grouped_bars(ax, values, fmt, xlim=(0, top * 1.25))
        ax.set_xlabel(label)
        ax.set_title(title, pad=18)
        legend_below(ax, -0.12)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(12, 7))
    values = {m: [memory[(memory.Config == c) & (memory.Model == m)]["Peak RSS (MiB)"].iloc[0] for c in CONFIGS]
              for m, _ in MODELS}
    grouped_bars(ax, values, "%.1f", xlim=(0, max(max(v) for v in values.values()) * 1.22))
    ax.set_xlabel("Peak Resident Set Size (MiB)")
    ax.set_title("Peak Process Memory (Separate Profiling Runs)", pad=18)
    legend_below(ax, -0.12)
    save(fig, "r5_holdout_memory")


def window_comparison(results):
    r4 = pd.read_csv(ONE_SECOND_RESULTS / "r4_final_test_results.csv")
    r4 = r4[r4["Type"] == "Individual"]
    labels, one_s, ten_s = [], [], []
    for model, _ in MODELS:
        for features, config in [(71, "All 71"), (25, "Final consensus top-25")]:
            labels.append(f"{model}\n{features} features")
            one_s.append(r4[(r4.Model == model) & (r4.Features == features)]["Accuracy"].iloc[0] * 100)
            ten_s.append(results[(results.Config == config) & (results.Model == model)]["Accuracy"].iloc[0] * 100)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 7))
    b1 = ax.barh(y - 0.19, one_s, height=0.36, color=GREY, label="1-s: r4 row-level test split (45,439 windows)")
    b2 = ax.barh(y + 0.19, ten_s, height=0.36, color=GREEN, label="10-s: r5 grouped holdout (6,096 windows)")
    for bars in [b1, b2]:
        ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=12, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(90, 100.8)
    ax.set_xlabel("Accuracy (%) — Axis starts at 90%")
    ax.set_title("Holdout Accuracy: 1-s (r4) vs. 10-s (r5) Windows", pad=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "r5_window_comparison_accuracy")


def window_comparison_cv():
    """1-second vs. 10-second windows with the same grouped CV and all 71 features."""
    summary = pd.read_csv(RESULTS_DIR / "baseline_cv_summary.csv")
    summary = summary[summary["Scheme"] == "grouped"]
    labels, one_s, ten_s, one_sd, ten_sd = [], [], [], [], []
    for model, _ in MODELS:
        part = summary[summary["Model"] == model].set_index("Window")
        labels.append(f"{model}\n71 features")
        one_s.append(part.loc["1s", "Accuracy mean"] * 100)
        ten_s.append(part.loc["10s", "Accuracy mean"] * 100)
        one_sd.append(part.loc["1s", "Accuracy std"] * 100)
        ten_sd.append(part.loc["10s", "Accuracy std"] * 100)
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(12, 6))
    b1 = ax.barh(y - 0.19, one_s, height=0.36, xerr=one_sd, capsize=5, color=GREY, label="1-s windows")
    b2 = ax.barh(y + 0.19, ten_s, height=0.36, xerr=ten_sd, capsize=5, color=GREEN, label="10-s windows")
    for bars in [b1, b2]:
        ax.bar_label(bars, fmt="%.2f", padding=24, fontsize=12, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(90, 101.5)
    ax.set_xlabel("Mean Accuracy (%) ± 1 SD — Axis starts at 90%")
    ax.set_title("Grouped 10-Fold CV Accuracy: 1-s vs. 10-s Windows", pad=18)
    legend_below(ax, -0.16)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "r5_window_comparison_grouped_cv")


def all_zero_windows():
    data = pd.read_csv(RESULTS_DIR / "audit_all_zero_by_category.csv")
    table = data.pivot(index="label2", columns="dataset", values="all_zero_share") * 100
    table = table.sort_values("1-second (r4)", ascending=False)
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 7))
    b1 = ax.barh(y - 0.19, table["1-second (r4)"], height=0.36, color=GREY, label="1-s windows")
    b2 = ax.barh(y + 0.19, table["10-second (r5)"], height=0.36, color=GREEN, label="10-s windows")
    for bars in [b1, b2]:
        ax.bar_label(bars, fmt="%.1f", padding=5, fontsize=12, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([CATEGORY_NAMES[s] for s in table.index])
    ax.invert_yaxis()
    ax.set_xlim(0, table.max().max() * 1.2)
    ax.set_xlabel("Windows with All 71 Features = 0 (%)")
    ax.set_title("Empty Observation Windows by Category", pad=18)
    legend_below(ax, -0.12)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "r5_all_zero_windows")


def lightgbm_confusion(results):
    part = results[results.Model == "LightGBM"].set_index("Config")
    vmax = part.loc[["All 71", "Final consensus top-25"], ["TN", "FP", "FN", "TP"]].max().max()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, config, title in zip(axes, ["All 71", "Final consensus top-25"], ["71 Features", "25 Features"]):
        r = part.loc[config]
        matrix = np.array([[r.TN, r.FP], [r.FN, r.TP]], dtype=int)
        display = ConfusionMatrixDisplay(matrix, display_labels=["Benign", "Attack"])
        display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d", im_kw={"vmin": 0, "vmax": vmax})
        for text in display.text_.ravel():
            text.set_fontsize(24)
            text.set_fontweight("bold")
        ax.set_title(f"LightGBM — {title}", fontsize=18, fontweight="bold", pad=15)
        ax.set_xlabel("Predicted Class", fontsize=16, fontweight="bold")
        ax.set_ylabel("Actual Class", fontsize=16, fontweight="bold")
        ax.tick_params(axis="both", labelsize=14)
    save(fig, "r5_lightgbm_confusion_71_vs_25")


def errors_by_category():
    errors = pd.read_csv(RESULTS_DIR / "holdout_errors_by_category.csv")
    part = errors[errors.Model == "LightGBM"]
    table = part.pivot(index="label2", columns="Config", values="errors")[["All 71", "Final consensus top-25"]]
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 7))
    b1 = ax.barh(y - 0.19, table["All 71"], height=0.36, color=BLUE, label="71 features")
    b2 = ax.barh(y + 0.19, table["Final consensus top-25"], height=0.36, color=ORANGE, label="25 features")
    for bars in [b1, b2]:
        ax.bar_label(bars, fmt="%d", padding=5, fontsize=12, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels([CATEGORY_NAMES[s] for s in table.index])
    ax.invert_yaxis()
    ax.set_xlim(0, table.max().max() * 1.25)
    ax.set_xlabel("Misclassified Holdout Windows")
    ax.set_title("LightGBM Holdout Errors by Category", pad=18)
    legend_below(ax, -0.12)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    save(fig, "r5_lightgbm_errors_by_category")


def cv_feature_count():
    summary = pd.read_csv(RESULTS_DIR / "fs10_subset_summary.csv")
    summary = summary[summary.Scheme == "grouped"]
    order = ["All 71", "Hybrid top-25", "Hybrid top-17", "Hybrid top-15", "Hybrid top-12"]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(12, 6.5))
    for i, (model, color) in enumerate(MODELS):
        part = summary[summary.Model == model].set_index("Config").loc[order]
        mean = part["Accuracy mean"] * 100
        ax.errorbar(x + (i - 0.5) * 0.12, mean, yerr=part["Accuracy std"] * 100, marker="o" if i == 0 else "s",
                    markersize=9, linewidth=2.8, capsize=5, color=color, label=model)
        for xi, value in zip(x, mean):
            ax.annotate(f"{value:.2f}", (xi + (i - 0.5) * 0.12, value),
                        xytext=(-12, 8) if i == 0 else (12, -8), textcoords="offset points",
                        ha="right" if i == 0 else "left", va="bottom" if i == 0 else "top",
                        fontsize=12, fontweight="bold", color=color,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    ax.set_xticks(x)
    ax.set_xticklabels(["71", "25", "17", "15", "12"])
    ax.set_xlabel("Number of Features")
    ax.set_ylabel("Mean CV Accuracy (%) ± 1 SD")
    ax.set_ylim(91, 100)
    ax.text(0.99, 0.02, "Axis starts at 91%", transform=ax.transAxes, ha="right", fontsize=12)
    ax.set_xlim(-0.6, len(order) - 0.4)
    ax.set_title("Grouped 10-Fold CV Accuracy by Feature Count (10-s)", pad=18)
    legend_below(ax, -0.16)
    ax.grid(axis="y", alpha=0.2)
    save(fig, "r5_cv_accuracy_by_feature_count")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(RESULTS_DIR / "holdout_results.csv")
    eff = pd.read_csv(RESULTS_DIR / "holdout_efficiency.csv")
    memory = pd.read_csv(RESULTS_DIR / "holdout_memory_profile.csv")
    holdout_performance(results)
    holdout_efficiency(eff, memory)
    window_comparison(results)
    all_zero_windows()
    lightgbm_confusion(results)
    errors_by_category()
    cv_feature_count()
    window_comparison_cv()


if __name__ == "__main__":
    main()
