"""Step 9: Measure peak process memory for each classifier with 71 and 25 features.

Each (classifier, feature count) pair runs in a fresh Python process, so the
peak resident set size (RSS) of one run is not affected by earlier runs. Each
worker loads the dataset, trains on the 80% development set and predicts the
20% test set. Completed measurements are skipped if the script is restarted.

Output: results/r4_memory_profile.csv
"""

import json
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

from common import (
    MODELS,
    N_SELECTED,
    RESULTS_DIR,
    create_pipeline,
    development_and_test_indices,
    features_and_target,
    load_prepared_dataset,
    load_splits,
)

OUTPUT_FILE = RESULTS_DIR / "r4_memory_profile.csv"
SELECTED_FILE = RESULTS_DIR / "r4_final_25_features.csv"
RESULT_PREFIX = "MEMORY_JSON:"


def peak_rss_mib():
    """Peak resident set size of this process so far, in MiB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # macOS reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return usage / (1024 ** 2)
    return usage / 1024


def worker(feature_count, model_name):
    """Train and test one classifier, then print its memory and time results."""
    df = load_prepared_dataset()
    X, y = features_and_target(df)

    train_idx, test_idx = development_and_test_indices(load_splits())

    if feature_count == 71:
        features = X.columns.tolist()
    else:
        features = pd.read_csv(SELECTED_FILE)["Feature"].tolist()
        if len(features) != N_SELECTED or not set(features).issubset(X.columns):
            raise ValueError(f"{SELECTED_FILE} must list {N_SELECTED} valid features.")

    X_train = X.iloc[train_idx][features]
    X_test = X.iloc[test_idx][features]
    y_train = y.iloc[train_idx]

    pipeline = create_pipeline(model_name)

    memory_before_fit = peak_rss_mib()

    start = perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = perf_counter() - start
    memory_after_fit = peak_rss_mib()

    start = perf_counter()
    predictions = pipeline.predict(X_test)
    prediction_time = perf_counter() - start
    peak_memory = peak_rss_mib()

    if len(predictions) != len(test_idx):
        raise RuntimeError("Number of predictions does not match the test set size.")

    result = {
        "Model": model_name,
        "Features": feature_count,
        "Peak RSS (MiB)": round(peak_memory, 2),
        "Peak RSS before fit (MiB)": round(memory_before_fit, 2),
        "Peak RSS through fit (MiB)": round(memory_after_fit, 2),
        "Fit Time (s)": round(fit_time, 3),
        "Prediction Time (s)": round(prediction_time, 3),
    }
    print(RESULT_PREFIX + json.dumps(result), flush=True)


def run_worker(feature_count, model_name):
    """Run one measurement in a separate Python process and return its result."""
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker",
         str(feature_count), model_name],
        capture_output=True,
        text=True,
    )

    if process.returncode != 0:
        print(process.stdout)
        print(process.stderr)
        raise RuntimeError(f"Memory measurement failed: {feature_count} features / {model_name}")

    for line in process.stdout.splitlines():
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])

    raise RuntimeError(f"No memory result returned for {feature_count} features / {model_name}")


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    results = pd.read_csv(OUTPUT_FILE).to_dict("records") if OUTPUT_FILE.exists() else []

    for count in [71, 25]:
        for name in MODELS:
            already_done = any(
                row["Model"] == name and int(row["Features"]) == count for row in results
            )
            if already_done:
                print(f"Already saved: {count} features / {name}")
                continue

            print(f"Measuring: {count} features / {name}", flush=True)
            result = run_worker(count, name)
            results.append(result)
            pd.DataFrame(results).to_csv(OUTPUT_FILE, index=False)

            print(
                f"  Peak: {result['Peak RSS (MiB)']:.1f} MiB | "
                f"Fit: {result['Fit Time (s)']:.2f}s",
                flush=True,
            )

    table = pd.DataFrame(results).pivot(
        index="Model", columns="Features", values="Peak RSS (MiB)"
    )
    print("\nPeak memory (MiB):")
    print(table.round(1).to_string())
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        main()
