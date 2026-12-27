# Model 2 — NeuMF (Neural Matrix Factorization) for GDSC ln(IC50)

Predicts `ln_ic50` for a (cell line, drug) pair from learned ID embeddings.

## Architecture (v1, `neumf.py`)

- **Bias branch:** `mu + b_cell + b_drug` (biases initialised to 0)
- **GMF branch:** 32-d cell and drug embeddings, element-wise product (32-d)
- **MLP branch:** separate 64-d cell and drug embeddings, concat (128) -> 64 -> 32 -> 16,
  BatchNorm + ReLU + Dropout(0.2) per hidden layer
- **Fusion:** concat[GMF 32; MLP 16] -> Linear(48 -> 1), added to the bias terms
- **Training:** Huber loss (delta 1.0), Adam lr 1e-3, ReduceLROnPlateau, batch 1024,
  weight decay 1e-5 on embeddings only, early stopping patience 10, seed 42, CPU

`neumf_v2.py` / `train_v2.py` add drug side information (putative_target multi-hot +
pathway one-hot, 124 dims) and optional drug dropout for drug cold start.

## Data splits (`data_splits.py`)

| split | description | train / val / test |
|---|---|---|
| `given_random` (warm start) | the shared Stratified Random Pair split (`data/splits/stratified_random_pair`, same `split_config.json`), used as-is, 70/15/15 | 169,425 / 36,306 / 36,305 |
| `unseen_cell` (cell cold start) | union of the three files regrouped by cell line, 80/10/10 | 193,022 / 24,372 / 24,642 |
| `unseen_drug` (drug cold start, extra) | union regrouped by drug, 80/10/10 | 191,187 / 26,002 / 24,847 |

Cold-start entities get the mean embedding of trained entities in the same
`tcga_desc` (cells) / `pathway_name` (drugs) group.

## How to run

The CSVs are not in the repo. Point the code at a folder holding
`train.csv`, `validation.csv`, `test.csv`, `split_config.json`:

```bash
export GDSC_DATA_DIR=/path/to/GDSC_Final_Dataset   # PowerShell: $env:GDSC_DATA_DIR="..."
export NEUMF_ROOT=/path/to/output_root               # optional; outputs go to $NEUMF_ROOT/results*, figures*
python src/neumf/train.py            # v1, all three splits (+ baselines)
python src/neumf/tune.py             # hyperparameter tuning on the warm-start split (--smoke for a quick run)
python src/neumf/train_ablation.py   # branch ablation (bias / +GMF / +MLP / full)
python src/neumf/train_v2.py --drug-dropout 0.3   # v2 with drug side information
python src/neumf/eval_val.py         # validation-set metrics
```

Without `NEUMF_ROOT`, outputs are written next to the `neumf` folder (`src/results*`,
`src/figures*`). Requirements: torch, numpy, pandas, scipy, matplotlib.

## Where the results are

- `results/neumf/warm_start_and_cold_start/results/` — v1 (`metrics.json`, `train_log.txt`, `artifacts.npz`)
- `results/neumf/warm_start_and_cold_start/results_v2*/` — v2 (dd=0.3: `results_v2`, dd=0: `results_v2_dd00`, dd=0.5: `results_v2_dd50`)
- `results/neumf/warm_start_and_cold_start/results_valmetrics/` — validation metrics
- `results/neumf/tuning/` — tuning runs (`tuning_summary.txt`, `tuning_results.json`)
- `results/neumf/ablation/` — branch ablation
- `results/neumf/RESULTS_ALL.md` — full write-up of all experiments (Chinese); `RESULTS.md` — v1 only
- `results/figures/neumf/` — v1 figures; subfolders `figures_v2*`, `figures_ablation`, `figures_v1_density`

## Headline test metrics (from `results/metrics.json` / `RESULTS_ALL.md`)

| split | model | RMSE | MAE | R² | Pearson/drug |
|---|---|---|---|---|---|
| warm start | additive cell+drug baseline | 1.1750 | 0.8712 | 0.8192 | 0.6375 |
| warm start | **NeuMF v1** | **0.8922** | **0.6559** | **0.8957** | 0.7784 |
| unseen cell | additive baseline | 1.5242 | 1.1334 | 0.6990 | n/a |
| unseen cell | NeuMF v1 | 1.3869 | 1.0178 | 0.7508 | 0.4437 |
| unseen cell | NeuMF v2 (dd=0.3) | 1.3738 | 1.0177 | 0.7555 | 0.4505 |
| unseen drug | additive baseline | 2.2638 | 1.8737 | 0.0597 | 0.6658 |
| unseen drug | NeuMF v1 | 2.6858 | 1.9845 | −0.3235 | 0.7027 |
| unseen drug | NeuMF v2 (dd=0.3) | 2.3374 | 1.8888 | −0.0024 | 0.6468 |

Tuning (warm start, `tuning_summary.txt`): best validation RMSE 0.8630 (exp09, MSE loss;
test RMSE 0.8727, R² 0.9003) vs 0.8850 for the baseline config (−2.49%).

Ablation (warm start test R²): bias 0.8168, bias+GMF 0.8972, bias+MLP 0.8761, full 0.8966.
