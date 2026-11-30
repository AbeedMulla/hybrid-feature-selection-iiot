"""Step 13: Peak process memory for the frozen holdout configurations.

These are separate runs, not the timing runs from step 12. Each configuration
and model runs in a fresh Python process that loads the 10-second dataset,
trains on the development records and predicts the holdout (the same procedure
as one_second/09_memory_profile.py). Peak memory (ru_maxrss) is read before
fitting, after fitting and after prediction. The times recorded here are only
for reference; the reported times come from step 12.

Output: results/holdout_memory_profile.csv
"""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from common import PREPARED_10S, RESULTS_DIR, SPLITS_10S, create_pipeline, load_dataset

OUTPUT = RESULTS_DIR / "holdout_memory_profile.csv"
FROZEN = json.loads((RESULTS_DIR / "frozen_configuration.json").read_text())
MODELS = ["LightGBM", "Random Forest"]
PREFIX = "MEMORY_JSON:"


def peak_rss_mib():
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return usage / (1024 ** 2) if sys.platform == "darwin" else usage / 1024   # macOS bytes, Linux KiB


def worker(config, model_name):
    df, X, y = load_dataset(PREPARED_10S)          # keep df loaded, as in one_second/
    splits = np.load(SPLITS_10S, allow_pickle=True)
    train_idx, test_idx = splits["dev_idx"], splits["test_idx"]
    features = X.columns.tolist() if config == "All 71" else FROZEN["configurations"][config]

    X_train = X.iloc[train_idx][features]
    X_test = X.iloc[test_idx][features]
    y_train = y.iloc[train_idx]
    pipeline = create_pipeline(model_name)

    before_fit = peak_rss_mib()
    start = perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = perf_counter() - start
    after_fit = peak_rss_mib()

    start = perf_counter()
    predictions = pipeline.predict(X_test)
    predict_time = perf_counter() - start
    peak = peak_rss_mib()
    assert len(predictions) == len(test_idx)

    print(PREFIX + json.dumps({
        "Config": config, "Model": model_name, "Features": len(features),
        "Peak RSS (MiB)": round(peak, 2), "Peak RSS before fit (MiB)": round(before_fit, 2),
        "Peak RSS through fit (MiB)": round(after_fit, 2),
        "Memory-run Fit Time (s)": round(fit_time, 3), "Memory-run Prediction Time (s)": round(predict_time, 3),
    }), flush=True)


def main():
    results = []
    for config in FROZEN["configurations"]:
        for model_name in MODELS:
            process = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", config, model_name],
                                     capture_output=True, text=True)
            if process.returncode != 0:
                print(process.stdout, process.stderr)
                raise RuntimeError(f"Memory measurement failed: {config} / {model_name}")
            line = next(l for l in process.stdout.splitlines() if l.startswith(PREFIX))
            results.append(json.loads(line[len(PREFIX):]))
            print(f"{config:24s} {model_name:13s} peak {results[-1]['Peak RSS (MiB)']:.1f} MiB", flush=True)
    pd.DataFrame(results).to_csv(OUTPUT, index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], sys.argv[3])
    else:
        main()
