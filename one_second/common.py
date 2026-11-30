"""Shared settings, data loading and classifiers for the one-second experiments."""

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# All paths are relative to this folder, so the scripts can be run from any
# working directory. The dataset folder is shared with ten_second/.
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT.parent / "dataset"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

PREPARED_DATASET = DATASET_DIR / "prepared_datasense.parquet"
SPLITS_FILE = RESULTS_DIR / "data_splits.npz"

RANDOM_STATE = 42
N_FOLDS = 10
TOP_K = 20            # size of each method's top-k list used for overlap analysis
N_SELECTED = 25       # final number of selected features
FEATURE_COUNTS = [8, 10, 15, 16, 20, 25]

MODELS = [
    "LightGBM",
    "XGBoost",
    "Random Forest",
    "Extra Trees",
    "Decision Tree",
    "KNN",
    "Linear SVM",
]

# Distance-based and linear classifiers need standardized inputs.
SCALED_MODELS = ["KNN", "Linear SVM"]

# Hard majority-voting ensembles: the first 3, 5 or 7 classifiers in MODELS.
ENSEMBLES = {
    "Top 3": MODELS[:3],
    "Top 5": MODELS[:5],
    "Top 7": MODELS[:7],
}


def load_prepared_dataset():
    """Load the prepared DataSense parquet file created by 01_prepare_dataset.py."""
    if not PREPARED_DATASET.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found: {PREPARED_DATASET}\n"
            "Download the DataSense dataset and run 01_prepare_dataset.py first "
            "(see README.md)."
        )
    return pd.read_parquet(PREPARED_DATASET)


def features_and_target(df):
    """Return the 71 numerical input features and the binary target (1 = attack)."""
    X = df.select_dtypes(include="number").drop(columns=["target"])
    y = df["target"].astype(int)
    return X, y


def load_splits():
    """Load the saved 60/20/20 train, validation and test row indices."""
    if not SPLITS_FILE.exists():
        raise FileNotFoundError(
            f"Split file not found: {SPLITS_FILE}\n"
            "Run 02_create_data_splits.py first."
        )
    return np.load(SPLITS_FILE)


def development_and_test_indices(splits):
    """Combine train + validation (80%) into the development set.

    The 20% test set is kept aside for the final holdout evaluation only.
    """
    development_idx = np.concatenate([splits["train_idx"], splits["val_idx"]])
    test_idx = splits["test_idx"]

    if len(np.intersect1d(development_idx, test_idx)) != 0:
        raise ValueError("Development and test indices overlap.")

    return development_idx, test_idx


def create_model(name):
    """Create one of the seven classifiers with the settings used in the thesis."""
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=100, n_jobs=2, verbosity=-1, random_state=RANDOM_STATE
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            n_jobs=2,
            random_state=RANDOM_STATE,
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100, n_jobs=2, random_state=RANDOM_STATE
        )
    if name == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=100, n_jobs=2, random_state=RANDOM_STATE
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(random_state=RANDOM_STATE)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=2)
    if name == "Linear SVM":
        return LinearSVC(max_iter=5000, dual=False, random_state=RANDOM_STATE)

    raise ValueError(f"Unknown model: {name}")


def create_pipeline(name):
    """Median imputation, optional scaling, then the classifier.

    Preprocessing is part of the pipeline, so it is fitted on training data only.
    """
    steps = [("imputer", SimpleImputer(strategy="median"))]

    if name in SCALED_MODELS:
        steps.append(("scaler", StandardScaler()))

    steps.append(("classifier", create_model(name)))
    return Pipeline(steps)


def continuous_scores(pipeline, X):
    """Attack probabilities, or SVM decision values, used for ROC-AUC."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def classification_metrics(y_true, y_pred, y_score):
    """Accuracy, precision, recall, F1 score (attack = positive class) and ROC-AUC."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1 Score": f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_true, y_score),
    }


def mean_and_std(results, group_columns, metrics):
    """Mean and standard deviation of each metric across folds."""
    summary = results.groupby(group_columns)[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric} {stat}" for metric, stat in summary.columns]
    return summary.reset_index()
