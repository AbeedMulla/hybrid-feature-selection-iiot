# Reproducibility notes

Supplementary details for the [main README](../README.md).

## Environment

- Python 3.11.7 with the package versions in `requirements.txt`.
- The experiments and figures were produced on macOS. Timing and memory
  results depend on the computer.
- Regenerated figures matched the saved figures pixel for pixel with
  Matplotlib's default macOS backend. Other backends (for example `Agg`) can
  change the image size by a few pixels.

## Hybrid feature ranking

Implemented in `feature_ranking.py` (identical in both folders).

- **XGBoost:** gain importance, 100 estimators, maximum depth 6, learning rate 0.1.
- **Mutual Information:** all features treated as continuous.
- **RFE:** primal `LinearSVC` (3,000 iterations) on standardized data with
  `step = 0.2` and `n_features_to_select = 1`. scikit-learn converts the step
  once into a fixed batch of int(0.2 × 71) = 14 features, so the feature count
  goes 71 → 57 → 43 → 29 → 15 → 1. This gives six elimination levels: one
  feature at level 1 and 14 at each of levels 2 to 6.
- **Aggregation:** `normalized = (71 - rank) / 70` for each method, and
  `consensus = mean of the three normalized ranks`. Tied values share the
  average rank. Ties in the final order are broken alphabetically.
- **Final list:** the ranking is computed in each of the ten training folds,
  and the final list contains the features with the highest mean consensus
  score across the folds.

## Classifier settings

| Classifier | Settings |
|---|---|
| LightGBM | 100 estimators, `verbosity = -1`, `n_jobs = 2` |
| XGBoost | 100 estimators, max depth 6, learning rate 0.1, `eval_metric = "logloss"`, `n_jobs = 2` |
| Random Forest | 100 estimators, `n_jobs = 2` |
| Extra Trees | 100 estimators, `n_jobs = 2` |
| Decision Tree | default settings |
| KNN | k = 5, standardized inputs, `n_jobs = 2` |
| Linear SVM | `LinearSVC`, primal, 5,000 iterations, standardized inputs |

All use `random_state = 42` where applicable. Median imputation (and scaling
for KNN and Linear SVM) is fitted on training data only. The majority-voting
ensembles are Top 3 (LightGBM, XGBoost, Random Forest), Top 5 (adds Extra Trees
and Decision Tree) and Top 7 (all seven).

## One-second experiments

- Split: stratified 60/20/20 (`random_state = 42`), saved in
  `one_second/results/data_splits.npz` (row indices only). Training and
  validation form the 80% development set used for ten-fold CV.
- `02_create_data_splits.py` does not overwrite the saved split; it checks that
  the split can be regenerated.
- Scripts 05, 06, 07, 09 and 10 resume from saved progress. With the included
  results they skip finished work. To rerun one from scratch, first move its
  output files (listed at the top of the script).
- Dependencies: 03, 04 and 05 need 02; 06, 08 and 10 need 05; 07 needs 05 and
  06; 09 needs 08; 11 needs 04, 06, 08 and 09; 12 needs 03, 08, 10 and 11.

Thesis figures in `one_second/figures/`:

| Figure | File | Figure | File |
|---|---|---|---|
| 5.1 | `three_method_venn` | 5.7 | `r4_lightgbm_confusion_comparison` |
| 5.2 | `combined_top25` | 5.8 | `r4_feature_selection_timing` |
| 5.3 | `r4_final_subset_performance` | 5.9 | `r4_training_time_comparison` |
| 5.4 | `r4_final_subset_training_time` | 5.10 | `r4_testing_time_comparison` |
| 5.5 | `f1_71_vs_25` | 5.11 | `memory_comparison` |
| 5.6 | `f1_comparison_zoomed` | | |

## Ten-second experiments

### Partitioning

- Each attack scenario is one group. Benign records are grouped into 2-minute
  blocks that cover all devices.
- Holdout: one fold of `StratifiedGroupKFold(5)`, stratified by attack category
  (6,096 records: 213 attack scenarios and 6 benign blocks).
- Development CV: `StratifiedGroupKFold(10)` on the other 23,934 records.
  Row-level 10-fold CV is reported only as a secondary benchmark; 53% of its
  validation windows overlap a training window in time.
- Robustness check: "session" folds that group attacks by category and capture
  date (scripts 06 and 07).
- Window comparison: the same grouped CV on the one-second development records
  (the one-second test set is not used).

### Running notes

- Scripts 02, 03, 04 and 10 also need the prepared one-second dataset.
  Scripts 03, 10, 15 and 17 read files in `one_second/results/`.
- **Split files are created locally.** The ten-second split files store a
  scenario or benign-block name for every record, so they are not published.
  `03_create_splits.py` creates `splits_10sec.npz` and `splits_1sec_dev.npz`;
  `07_cv_feature_rankings_10s.py` creates `splits_10sec_session.npz` (and also
  recomputes the fold rankings). The files used in the thesis had these SHA-256
  hashes:

  | File | SHA-256 |
  |---|---|
  | `splits_10sec.npz` | `4f241aef566f03e42e4f5672f7112c150395972bac56712ba28cc8bb0387d93c` |
  | `splits_1sec_dev.npz` | `7a39c3bf8b04655d7429881770881b5366522ebc9b1b8a970832f33bc337d948` |
  | `splits_10sec_session.npz` | `c7a74586a935306c6e5b47e5449e00d10dce2757ee1b8698dc230231a7631406` |

  The first hash is also stored in `frozen_configuration.json`. Scripts 12 and
  16 stop if the 10-second split does not match it. The files contain Python
  object arrays, so the hashes may differ with other NumPy versions.
- `10_cv_top15_10s.py` must run directly after `08`. It adds the 15-feature
  rows to the outputs of `08` and checks that earlier rows are unchanged. With
  the included results it stops, because the 15-feature rows already exist.
- `11_freeze_configuration.py` refuses to overwrite `frozen_configuration.json`,
  and `12_holdout_evaluation.py` refuses to run if holdout results exist.
- `13_holdout_memory_profile.py` measures memory in separate processes that
  train on the development set and predict the holdout set; its results are
  used only for memory.
- **Prediction files are created locally.** Per-window prediction files
  (`*predictions*.csv.gz`) and `metadata_10sec.csv` are written by scripts 04,
  08, 10 and 12 and are not published. `14_final_summary.py` and
  `16_verify_holdout.py` need these files, so they only run after those
  scripts have been run locally.
- "Paper 13" is the 13 numerical features of the 17-feature subset in
  Firouzi et al. (2025), Table 7. The 4 list-type features are not numerical
  columns in our data.

## Files not included

| Not included | Reason | How to obtain |
|---|---|---|
| Raw and prepared datasets | Distributed by the dataset authors | Official download, then the `01_` scripts |
| Ten-second split files | Contain per-record scenario names | `ten_second/03` and `07` |
| Per-window predictions and per-record metadata | Per-record data | `ten_second/04`, `08`, `10`, `12` |
| Logs, backups and exploratory analysis | Not needed for the results | — |

## Checks before publication

These checks were run on the author's machine:

- Every published result and figure file was compared by SHA-256 with the
  original experiment outputs. The only intended difference is
  `ten_second/results/study_comparison.csv`, where references to the
  Firouzi et al. paper now give section and figure numbers. Its numbers are
  unchanged.
- The scripts that do not train models were rerun on the original prepared
  datasets. Their CSV outputs and the regenerated split files were
  byte-identical to the originals, and `16_verify_holdout.py` passed all 47
  checks using the original prediction files.
- `ten_second/01_prepare_10s_dataset.py` reproduced the original prepared
  ten-second dataset exactly.

Model training, feature ranking and holdout evaluation were **not** rerun for
publication, so full end-to-end reproducibility has not been verified.
