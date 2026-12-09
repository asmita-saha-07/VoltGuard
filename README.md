# VoltGuard: Predicting Battery State of Health on Unseen Cells
https://myvoltguard.streamlit.app/

Can a model estimate a lithium-ion battery's state of health (SOH) from voltage and temperature measurements alone, on a battery it has never seen?

This project compares classic ML models and small neural networks on four NASA battery cells, using leave-one-cell-out validation so that every score comes from a cell the model was not trained on.

## Data

- **Source:** NASA Prognostics Center of Excellence Li-ion battery aging dataset (cells B0005, B0006, B0007, B0018). The four raw `.mat` files are included in this repo under `data/raw/`.
- **Size:** 636 discharge cycles in total (168 for B0005, B0006 and B0007, and 132 for B0018). All four cells were tested at ambient temperature of 24 °C.
- **Unit of data:** one row per discharge cycle, built from the raw charge/discharge/impedance operations (`notebooks/load_data.py`).

## Target and features

- **Target:** SOH = discharge capacity divided by the median capacity of that cell's first 5 discharge cycles. Each cell is compared with its own starting point.
- **Features:** `v_mean`, `v_min`, `temp_mean`, `temp_max` (summaries of each discharge).
- **Deliberately not used as inputs:**
  - `capacity`: SOH is computed from it, so it would leak the answer.
  - `cycle`: left out so the model has to judge health from the measurements.
  - `ambient_temp`: constant (24 °C) in every row. Hence, the column was dropped.
  - `battery_id`: used only to split the data, never as a feature.

## Validation

- **Leave-one-cell-out:** train on three cells, test on the fourth, and repeat so each cell is the test cell once.
- **Scaling** is fit on the training cells only in every round. Testing cell is transformed.
- **Baseline:** always predict the average/mean SOH of the training cells. Every score below is shown next to it.
- **Metric:** mean absolute error (MAE) in SOH units. 0.03 means about 3 percentage points off on average.

## Results

### Classic ML models (test MAE per held-out cell, lower is better)

| Model | B0005 | B0006 | B0007 | B0018 | Average |
|---|---|---|---|---|---|
| Linear regression | 0.023 | 0.036 | 0.059 | 0.011 | 0.032 |
| Ridge | 0.023 | 0.037 | 0.049 | 0.011 | 0.030 |
| Random forest | 0.039 | 0.046 | 0.020 | 0.027 | 0.033 |
| XGBoost | 0.043 | 0.048 | 0.021 | 0.029 | 0.035 |
| *Baseline (guess the average/mean)* | 0.094 | 0.136 | 0.081 | 0.075 | 0.096 |

### Neural networks

The networks read a window of the last 10 cycles (4 features each) and predict the SOH of the last cycle. Windows are built inside each cell, so a window never crosses from one battery into another. Because of this, each cell loses its first 9 cycles, and the baseline below is computed on these windowed rows.

| Model | B0005 | B0006 | B0007 | B0018 | Average |
|---|---|---|---|---|---|
| ANN (flattened window) | 0.131 | 0.093 | 0.047 | 0.052 | 0.081 |
| LSTM | 0.157 | 0.056 | 0.047 | 0.089 | 0.087 |
| *Baseline (guess the average/mean)* | 0.090 | 0.131 | 0.078 | 0.068 | 0.092 |

## What I found

- All four classic models were more accurate than the baseline on average, and beat it on every held-out cell.
- No classic model won everywhere. Linear regression and Ridge were the most accurate on three cells, but linear regression was much weaker on B0007 (MAE 0.059). Random forest and XGBoost were the best on B0007 and were more consistent, though less accurate on the other cells.
- The neural networks were less accurate than the classic models. On the cells where they did worst (B0005, and B0018 for the LSTM), they were worse than guessing the average.
- Neural network results were not stable between runs. A first LSTM run averaged 0.073 MAE and a second run of the same code averaged 0.087, with large swings on individual cells. Differences between neural models of this size should be treated as noise.

I did not test why B0007 is harder for the linear models. One possibility is that its voltage level differs from the other cells for reasons unrelated to health, but this is my guess and I did not check it.

## Other models I tried

I also trained a GRU, a BiLSTM, a simple RNN and a 1D CNN with the same setup. Their average MAE was 0.097, 0.121, 0.080 and 0.115 respectively. None of them beat the classic models, and several were worse than the baseline on average, so they are not included in the tables above to keep the comparison focused.

## Limitations

- **Only four cells.** With so few test cells, a single cell can change a model's ranking, and averages are noisy.
- **Small training set for the networks** (about 450 overlapping windows), which likely explains their inconsistency.
- **Single runs.** Apart from the LSTM comparison above, neural models were run once per test cell.
- **Different test rows for ML and neural models.** The networks are scored on windowed rows (first 9 cycles of each cell dropped), while the classic models use all cycles.
- **The data stops around the end-of-life point for these cells.** I did not build an RUL (remaining useful life) model.

## Ideas for next steps

- Features relative to each cell's own starting values (value minus the median of its first 5 cycles), to remove cell-to-cell offsets.
- Average several random seeds for the neural networks.
- Add more cells, or a second dataset, to test whether the neural models improve with more data.
- RUL prediction.

## Repo structure

```
VoltGuard/
├── data/            # raw .mat files, cleaned and processed CSVs
├── notebooks/       # load_data.py, preprocessing and training scripts
├── results/         # ml_results.csv, dl_results.csv
└── README.md
```

## How to run

1. Run `notebooks/load_data.py` to build the one-row-per-discharge table.
2. Run the preprocessing script to add the SOH column.
3. Run the training script to reproduce the result tables.

Requirements: Python 3.11, pandas, NumPy, scikit-learn, XGBoost, TensorFlow/Keras, matplotlib.
