# Hybrid Rank-Based Feature Selection for Computationally Efficient Intrusion Detection in Industrial IoT Networks

This repository contains the code, results and figures for my Bachelor of
Computer Science (Honours) thesis at Dalhousie University.

## Overview

Intrusion detection models for Industrial IoT (IIoT) networks often use many
traffic features, and many of them are redundant. This project tests whether a
smaller feature set, chosen by combining three feature selection methods, can
keep binary detection performance (benign vs. attack) close to the full set of
71 numerical features while reducing training time, prediction time and memory
use.

The work has two parts, both on the DataSense CIC IIoT 2025 dataset:

| | One-second experiments | Ten-second experiments |
|---|---|---|
| Folder | `one_second/` (file prefix `r4_`) | `ten_second/` (file prefixes `r5_`, `fs10_`) |
| Windows | 1 s, 227,191 records | 10 s, 30,030 records |
| Split | Stratified row-level 60/20/20 | Grouped: each attack scenario or 2-minute benign block stays in one partition |
| Evaluation | 10-fold CV + holdout (45,439 records) | Grouped 10-fold CV + holdout (6,096 records) |
| Classifiers | Seven classifiers and majority voting | LightGBM and Random Forest |

The one-second experiments are the main study. The ten-second experiments
repeat the method with longer windows and a grouped split, so that windows from
the same attack scenario are never in both training and test data.

## Method

1. **Rank the 71 features with three methods** using training data only:
   XGBoost gain importance (embedded), Mutual Information (filter) and
   Recursive Feature Elimination with a linear SVM (wrapper). RFE removes a
   fixed batch of 14 features per step (`step = 0.2` of 71).
2. **Combine the rankings.** Each method's ranks are scaled to 0–1 and the
   three scores are averaged with equal weights.
3. **Repeat inside each cross-validation fold** and keep the features with the
   highest mean score across the ten folds.
4. **Compare subsets** of different sizes against all 71 features using
   accuracy, precision, recall, F1 score (attack class), ROC-AUC, training
   time, prediction time and peak process memory.

Classifiers use fixed, untuned settings (for example, 100 trees for LightGBM,
XGBoost and Random Forest) and `random_state = 42`. Preprocessing is fitted on
training data only. In the ten-second experiments, the final configurations
were saved in `ten_second/results/frozen_configuration.json` before the holdout
was evaluated. Full settings are in each folder's `common.py` and
`feature_ranking.py`.

## Dataset

The dataset is not included. Download it from the
[official DataSense page](https://www.unb.ca/cic/datasets/iiot-dataset-2025.html)
and cite:

> A. Firouzi, S. Dadkhah, S. A. Maret and A. A. Ghorbani, "DataSense: A
> Real-Time Sensor-Based Benchmark Dataset for Attack Analysis in IIoT with
> Multi-Objective Feature Selection," *Electronics*, vol. 14, no. 20, p. 4095,
> 2025. <https://doi.org/10.3390/electronics14204095>

The experiments use `attack_samples_1sec.csv`, `benign_samples_1sec.csv`,
`attack_samples_10sec.csv` and `benign_samples_10sec.csv`. See
[`dataset/README.md`](dataset/README.md) for where to place them.

## Repository structure

```
hybrid-feature-selection-iiot/
├── README.md
├── requirements.txt
├── docs/REPRODUCIBILITY.md   detailed run notes, file guide and checks
├── dataset/                  place the downloaded data here (not tracked)
├── one_second/               scripts 01–12, results/, figures/
└── ten_second/               scripts 01–17, results/, figures/ (thesis figures in figures/publication/)
```

The scripts in each folder are numbered in the order they are run. Each script
starts with a short description of its inputs and outputs.

## Installation

The experiments were run with Python 3.11.7.

```bash
git clone https://github.com/AbeedMulla/hybrid-feature-selection-iiot.git
cd hybrid-feature-selection-iiot
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The memory profiling scripts use Python's `resource` module, which is not
available on Windows.

## Running the experiments

1. Extract the four CSV files into `dataset/` as described in
   [`dataset/README.md`](dataset/README.md).
2. Run the scripts in numerical order, first in `one_second/`, then in
   `ten_second/`:

   ```bash
   python one_second/01_prepare_dataset.py
   python one_second/02_create_data_splits.py
   # ... up to one_second/12_generate_figures.py, then ten_second/01 to 17
   ```

The `results/` folders already contain the thesis results, and rerunning a
script overwrites its outputs. Some scripts protect earlier results: for
example, the ten-second holdout script refuses to run a second time. The
ten-second split files and per-window prediction files are not included and
must be created locally; see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
Timing and memory results depend on the computer.

The tables and figures can be rebuilt from the saved CSV files without the
dataset by running `one_second/11–12` and `ten_second/05`, `09`, `15` and `17`.

## Main results

LightGBM results with all 71 features and the 25 hybrid-selected features:

| Experiment | Evaluation | Features | Accuracy | F1 score | Training time |
|---|---|---:|---:|---:|---:|
| One-second | 10-fold CV | 71 | 94.48 ± 0.14% | 92.56% | 1.84 s |
| | | 25 | 94.36 ± 0.14% | 92.39% | 0.89 s |
| | Holdout | 71 | 94.63% | 92.79% | 1.861 s |
| | | 25 | 94.53% | 92.63% | 0.982 s |
| Ten-second | Grouped 10-fold CV | 71 | 98.32 ± 1.08% | 98.45% | 0.35 s |
| | | 25 | 98.20 ± 1.23% | 98.35% | 0.24 s |
| | Holdout | 71 | 99.13% | 99.21% | 0.425 s |
| | | 25 | 99.03% | 99.12% | 0.249 s |

CV values are the mean over ten folds (± standard deviation for accuracy).

- With 25 of 71 features (a 64.8% reduction), accuracy dropped by about
  0.1 pp in both experiments, while LightGBM training time fell by about half
  (one-second) and by about a third (ten-second CV).
- In the one-second holdout run, LightGBM's peak process memory fell from
  726.7 MiB to 474.5 MiB. In the ten-second runs, most of the measured memory
  was process overhead, so the differences there are small.
- Majority-voting ensembles did not improve on LightGBM alone.
- Smaller ten-second subsets (12–17 features) lost about 1–2.6 pp of CV
  accuracy and were less stable across folds.
- The higher accuracy with ten-second windows is linked mainly to empty
  windows. Half of the benign one-second windows have all 71 features equal to
  zero (2.9% of ten-second windows), and identical windows with different
  labels limit any classifier to 95.73% accuracy on the one-second data.

## Limitations

- Only one dataset and binary classification were studied.
- The one-second holdout partition was also evaluated in earlier experiment
  rounds. It was never used for training or feature selection, but it is not a
  completely unseen test set.
- The one-second split is row-level, so related records can appear in both
  development and test data. The grouped ten-second experiments address this.
- The ten-second holdout is small, and some attack categories have very few
  scenarios (for example, one web attack scenario).
- Hyperparameters and rank-aggregation weights were not tuned.
- Timing and memory were measured on one computer, mostly in single runs.
- The comparison with Firouzi et al. uses only the 13 numerical features of
  their 17-feature subset, so it is not a reproduction of their method.

## Acknowledgements

This research was completed as part of the Bachelor of Computer Science
(Honours) program at Dalhousie University, under the supervision of
Dr. Srinivas Sampalli. I also thank Dr. Darshana Upadhyay for research
guidance. The DataSense dataset was created by the Canadian Institute for
Cybersecurity, University of New Brunswick.
