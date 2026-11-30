"""Step 11: Freeze the holdout configurations before the holdout is used.

Saves results/frozen_configuration.json with the feature lists, model settings,
the hash of the split file and the reason for choosing 25 features (based on
development data only). The script stops if the file already exists or if any
holdout results exist.
"""

import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from common import PAPER_13, RANDOM_STATE, RESULTS_DIR, SPLITS_10S

FROZEN_FILE = RESULTS_DIR / "frozen_configuration.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if FROZEN_FILE.exists():
        raise SystemExit(f"{FROZEN_FILE} already exists; the configuration is already frozen.")
    if list(RESULTS_DIR.glob("holdout_*")):
        raise SystemExit("Holdout result files already exist; refusing to freeze afterwards.")

    feature_files = {k: RESULTS_DIR / f"fs10_final_{k}_features.csv" for k in [25, 15]}
    configurations = {
        "All 71": "all 71 numerical features",
        "Final consensus top-25": pd.read_csv(feature_files[25])["Feature"].tolist(),
        "Final consensus top-15": pd.read_csv(feature_files[15])["Feature"].tolist(),
        "Paper 13 (partial)": PAPER_13,
    }

    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "holdout_used_before_freezing": False,
        "split_file": SPLITS_10S.name,
        "split_file_sha256": sha256(SPLITS_10S),
        "training_data": "full 10-s development partition (dev_idx, 23,934 rows)",
        "evaluation_data": "10-s grouped holdout partition (test_idx, 6,096 rows), evaluated once",
        "models": {
            "LightGBM": {"n_estimators": 100, "n_jobs": 2, "verbosity": -1, "random_state": RANDOM_STATE},
            "Random Forest": {"n_estimators": 100, "n_jobs": 2, "random_state": RANDOM_STATE},
            "preprocessing": "SimpleImputer(strategy='median') fitted on training data",
            "decision_rule": "default predict() (probability 0.5 / majority vote)",
        },
        "configurations": configurations,
        "feature_list_sha256": {f"top-{k}": sha256(p) for k, p in feature_files.items()},
        "feature_selection": "r4 hybrid ranking (XGBoost gain, Mutual Information, Linear SVM-RFE, "
                             "equal-weight normalized rank aggregation) computed inside each grouped "
                             "training fold; final lists = highest mean consensus score over the 10 folds",
        "primary_configuration": "LightGBM + final consensus top-25",
        "reason_for_25_features": (
            "Grouped 10-fold development CV: top-25 was 0.12 pp (LightGBM) and 0.14 pp (Random Forest) "
            "below all 71 features in accuracy, with about 33% (LightGBM) / 25% (RF) less training time "
            "and no added unavoidable errors (development ceiling 99.87%). Top-17, top-15 and top-12 lost "
            "about 1-2.6 pp; top-15 lost 1.87 pp (LightGBM) and 1.63 pp (RF) and was unstable because "
            "timing features fell out of the top-15 in 6 of 10 folds. The session-grouping robustness "
            "check gave the same ordering. The holdout was not used for this choice."
        ),
        "secondary_configurations": "All 71 (reference), top-15 (mentor request), Paper 13 "
                                    "(partial comparison: 13 numerical features of Firouzi et al.'s "
                                    "17; the 4 list-type features are not available as numerical columns)",
    }
    FROZEN_FILE.write_text(json.dumps(frozen, indent=2))
    print("Frozen:", FROZEN_FILE)
    print(json.dumps({k: (v if isinstance(v, str) else len(v)) for k, v in configurations.items()}, indent=2))


if __name__ == "__main__":
    main()
