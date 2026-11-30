# Dataset folder

Place the DataSense CIC IIoT 2025 files here. They are not tracked by Git.

```
dataset/
├── attack_data/
│   ├── attack_samples_1sec.csv      one-second experiments
│   └── attack_samples_10sec.csv     ten-second experiments
└── benign_data/
    ├── benign_samples_1sec.csv
    └── benign_samples_10sec.csv
```

Download: <https://www.unb.ca/cic/datasets/iiot-dataset-2025.html>

Then run, from the repository folder:

```bash
python one_second/01_prepare_dataset.py        # creates dataset/prepared_datasense.parquet
python ten_second/01_prepare_10s_dataset.py    # creates dataset/prepared_datasense_10sec.parquet
```

See the main [README](../README.md) for details and the dataset citation.
