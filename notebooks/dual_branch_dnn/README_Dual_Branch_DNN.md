# Dual-Branch DNN: Drug Sensitivity Prediction

## Overview

Predict the natural logarithm of IC50 (`ln_ic50`) using GDSC cell-line, drug, and experimental features. The model uses 17 input fields: 11 cell-line features, 4 drug features, and 2 experimental concentration features. Categorical features and entity IDs are embedded, and two DNN branches produce separate 32-dimensional representations. The representations are concatenated with the two standardized log-concentration features and passed to an MLP regression head with a single linear output.

## Data

Use the original shared GDSC splits, not a newly randomized split. Source: [GDSC dataset on Kaggle](https://www.kaggle.com/datasets/samiraalipour/genomics-of-drug-sensitivity-in-cancer-gdsc). Follow the dataset's applicable terms before redistributing data or derived predictions. No raw dataset is included in this notebook package.

| Scenario | Train | Validation | Test |
|---|---:|---:|---:|
| Warm Start (stratified random pair split) | 169,425 | 36,306 | 36,305 |
| Unseen Cell Line (cell-disjoint split) | 193,022 | 24,372 | 24,642 |

The Warm Start splits contain known cell lines and drugs but disjoint cell–drug pairs. Unseen Cell Line uses disjoint cell lines (775/97/97), while retaining known drugs. Encoders and concentration scalers are fitted using only each training split. Outcome-derived variables such as AUC and Z-score are excluded.

## Required repository layout

The paths below follow the existing group repository. If the shared dataset is placed elsewhere, set `GDSC_WARM_DATA_DIR` and `GDSC_COLD_DATA_DIR` or edit `DATA_DIR` in Cell 2. Extract the dataset archives so the listed files are directly under their respective directories (no extra ZIP wrapper directory).

```text
repository/
├── data/splits/
│   ├── stratified_random_pair/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   ├── test.csv
│   │   ├── feature_config.json
│   │   └── split_config.json
│   └── unseen_cell/
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       └── split_info.json
├── notebooks/dual_branch_dnn/
│   ├── GDSC_Dual_Branch_DNN_With_ID.ipynb
│   ├── GDSC_Dual_Branch_DNN_Ablation.ipynb
│   ├── GDSC_Dual_Branch_DNN_Cell_Cold_Start.ipynb
│   └── README_Dual_Branch_DNN.md
├── results/dual_branch_dnn/
│   ├── warm_start/
│   │   ├── final_model/
│   │   │   ├── best_model.pt
│   │   │   ├── embedding_dims.json
│   │   │   ├── experiment_config.json
│   │   │   ├── preprocessing.joblib
│   │   │   ├── training_history.csv
│   │   │   └── validation_results.csv
│   │   ├── hyperparameter_results.csv
│   │   ├── hyperparameter_comparison.csv
│   │   ├── test_results.csv
│   │   ├── test_predictions.csv
│   │   ├── split_comparison.csv
│   │   └── final_summary.json
│   ├── ablation/
│   │   ├── ablation_results.csv
│   │   └── ablation_comparison.csv
│   └── cell_cold_start/
│       ├── final_model/    # copy the six files from cold_exp03
│       ├── cold_start_results.csv
│       ├── cold_start_comparison.csv
│       ├── test_results.csv
│       ├── test_predictions.csv
│       └── split_comparison.csv
└── figures/dual_branch_dnn/
    ├── warm_start/
    │   ├── hyperparameter_comparison_fixed.png
    │   ├── learning_curves.png
    │   └── actual_vs_predicted.png
    ├── ablation/
    │   └── ablation_comparison.png
    ├── cell_cold_start/
    │   ├── cold_start_comparison.png
    │   └── cold_start_learning_curves.png
    └── comparison/
        └── scenario_predictions.png
```

Additional analysis CSV/PNG files may be placed under the corresponding results/figures folders. Copy the original Warm Start `final_results/final_model` checkpoint and associated files to `results/dual_branch_dnn/warm_start/final_model`. Copy all six files from the original Cell Cold-start `cold_exp03` folder to `results/dual_branch_dnn/cell_cold_start/final_model`. Do not mix the preprocessing artifacts from these two scenarios. Only load trusted `.pt` and `joblib` files.

## Environment and execution

Python 3 and Jupyter or Google Colab. Required Python packages: `torch`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`, `ipython`, `ipykernel`, `jupyter`, and `jinja2` (for pandas styled tables). Install via the group's `requirements.txt`; ensure a compatible PyTorch build for your CPU or GPU. Original runs used Google Colab with an NVIDIA Tesla T4 GPU and seed 42. Exact package versions should match the original run where available. GPU training is recommended for full reproduction.

Open the notebooks from inside the repository. The project root is detected from the working directory and its parents; set `GDSC_REPO_ROOT` to the cloned repository's absolute path if necessary. For Colab, clone or mount the repository and set the working directory to its root before running. There is no personal Google Drive dependency.

### Option A: Evaluate the published models (default)

Keep `RUN_TRAINING = False` in Cell 2 and run all cells in order. The Warm Start notebook loads the reported exp14 checkpoint; the Unseen Cell Line notebook loads the reported cold_exp03 checkpoint. The notebooks verify their saved preprocessing against the shared split, run evaluation, and regenerate the analysis. The ablation notebook displays the saved validation comparison without retraining. The Cell Cold-start comparison reads published Warm Start predictions and metrics, so those files must also be present. Images for archived training curves are displayed if present.

### Option B: Reproduce training

Set `RUN_TRAINING = True` in Cell 2 and run all cells in order:

1. Warm Start: run the 15 hyperparameter experiments. The final evaluation uses the reported fixed exp14 configuration, and the new validation ranking is also displayed.
2. ID Ablation: retrain the three reduced-ID variants. Both IDs reuses the original exp14 checkpoint and validation metrics. To use a separately retrained exp14 instead, update `BEST_EXP_DIR` in Cell A1.
3. Unseen Cell Line: train the three Cell ID strategies independently using the cell-disjoint split. The final evaluation uses the reported fixed cold_exp03 configuration. To compare against newly regenerated Warm Start test results instead of the published ones, change `WARM_RESULTS_DIR` in Cell 2.

All newly produced files go to `runs/dual_branch_dnn/`, rather than overwriting published results. Existing completed experiments with matching configurations may be reused by the original training loops. For an independent fresh run, move the old `runs/dual_branch_dnn/` directory before execution. Add `runs/dual_branch_dnn/` to the group `.gitignore` (check that the rule does not exclude the two published checkpoints). Exact scores and runtimes may differ across software and hardware environments.

## Reported results

| Test metric | Warm Start (exp14) | Unseen Cell Line (cold_exp03) |
|---|---:|---:|
| MAE | 0.703486 | 0.998246 |
| MSE | 0.924072 | 1.840958 |
| RMSE | 0.961287 | 1.356819 |
| R² | 0.878968 | 0.761481 |
| Parameters | 210,535 | 185,695 |

The Warm Start model uses Adam (learning rate 0.001), batch size 1024, Huber loss (delta 1.0), dropout 0.05, 128-dimensional cell and drug ID embeddings, and early stopping with patience 10. The maximum epoch count is 200. Model selection in the original experiments uses validation RMSE. Cell ID dropout masks IDs with probability 0.3 during training; all unseen cell IDs map to the unknown index at validation/test time. These experiments do not establish clinical efficacy or generalization to entirely unseen drugs.
