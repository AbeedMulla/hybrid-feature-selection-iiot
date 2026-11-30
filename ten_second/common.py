"""Shared settings for the ten-second experiments.

The classifier settings are the same as in one_second/common.py, so only the
window length and the way the data are split change.
"""

from pathlib import Path

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

# All paths are relative to this folder, so the scripts can be run from any
# working directory. The dataset folder is shared with one_second/.
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT.parent / "dataset"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

PREPARED_10S = DATASET_DIR / "prepared_datasense_10sec.parquet"

# Split files written by 03_create_splits.py and 07_cv_feature_rankings_10s.py
SPLITS_10S = RESULTS_DIR / "splits_10sec.npz"
SPLITS_1S_DEV = RESULTS_DIR / "splits_1sec_dev.npz"
SPLITS_SESSION = RESULTS_DIR / "splits_10sec_session.npz"

# One-second dataset, split and results (only read, never changed)
ONE_SECOND_RESULTS = ROOT.parent / "one_second" / "results"
PREPARED_1S = DATASET_DIR / "prepared_datasense.parquet"
SPLITS_1S = ONE_SECOND_RESULTS / "data_splits.npz"

RANDOM_STATE = 42
N_FOLDS = 10
TOP_K = 20            # top-k list size for the overlap between the three methods

# The 13 numerical features of the 17-feature subset in Firouzi et al. (2025),
# Table 7. The 4 list-type features are not numerical columns in our data.
PAPER_13 = [
    "log_messages_count",                  # Messages Count
    "log_data-ranges_avg",                 # Data Range Mean
    "network_fragmented-packets",          # Fragmented Packets
    "network_interval-packets",            # Packet Interval
    "network_packets_all_count",           # Packets All Count
    "network_ips_all_count",               # IPs All Count
    "network_packet-size_std_deviation",   # Packet Size Std. Dev.
    "network_protocols_all_count",         # Protocols All Count
    "network_time-delta_avg",              # Time Delta Mean
    "network_ttl_avg",                     # TTL Mean
    "network_window-size_avg",             # Window Size Mean
    "network_ip-flags_max",                # IP Flags Maximum
    "network_tcp-flags-psh_count",         # TCP PSH Flag Count
]

# Metadata kept for splitting and error analysis only (never used as features)
METADATA_COLUMNS = [
    "label1", "label2", "label3", "label4", "label_full",
    "device_name", "timestamp_start", "timestamp_end",
]


def load_dataset(path):
    """Prepared dataset, its 71 numerical features and the binary target."""
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {path}\n"
            "Download the DataSense dataset and run the preparation scripts first "
            "(see README.md)."
        )
    df = pd.read_parquet(path)
    X = df.select_dtypes(include="number").drop(columns=["target"])
    y = df["target"].astype(int)
    return df, X, y


def create_model(name):
    """Same settings as one_second/common.py."""
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=100, n_jobs=2, verbosity=-1, random_state=RANDOM_STATE
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100, n_jobs=2, random_state=RANDOM_STATE
        )
    raise ValueError(f"Unknown model: {name}")


def create_pipeline(name):
    """Median imputation followed by the classifier, as in one_second/."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", create_model(name)),
    ])


def all_metrics(y_true, y_pred, y_score):
    """Attack-class, weighted and macro metrics, plus the confusion matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision (attack)": precision_score(y_true, y_pred, zero_division=0),
        "Recall (attack)": recall_score(y_true, y_pred, zero_division=0),
        "F1 (attack)": f1_score(y_true, y_pred, zero_division=0),
        "F1 (weighted)": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1 (macro)": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def all_zero_mask(X):
    """Rows where all numerical features are zero (no traffic and no logs)."""
    return (X.to_numpy() == 0).all(axis=1)


def conflict_ceiling(X, y):
    """Highest possible accuracy when identical feature vectors have different labels.

    Each group of identical vectors can only get one prediction, so the best any
    classifier can do is predict the majority label of each group.
    """
    keys = pd.util.hash_pandas_object(X, index=False)
    counts = pd.crosstab(keys, y)
    errors = counts.min(axis=1).sum()
    conflicting = counts[(counts > 0).all(axis=1)]
    return {
        "unique_vectors": len(counts),
        "conflicting_vectors": len(conflicting),
        "rows_in_conflicting_vectors": int(conflicting.to_numpy().sum()),
        "irreducible_errors": int(errors),
        "accuracy_ceiling": 1 - errors / len(y),
    }
