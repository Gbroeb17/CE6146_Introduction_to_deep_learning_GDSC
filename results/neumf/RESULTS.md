# NeuMF on GDSC — full training run

> **此檔只涵蓋 v1（無藥物側資訊）的實驗，其結論已被後續實驗更新。**
> 全部實驗的彙整請看 [`RESULTS_ALL.md`](RESULTS_ALL.md)。特別是下方
> 「not usable for predicting absolute IC50 of a drug it has never seen」
> 這個結論，在加入 `putative_target` multi-hot 之後已不再成立：
> unseen drug 的 R² 從 −0.3235 改善到 −0.0024。

Target: `ln_ic50`. 242,036 rows, 969 cell lines, 295 drugs.
Seed 42 everywhere. CPU only (torch 2.16.0+cpu), total training time ~5 min.

## Splits

| split | source | train / val / test | unseen in test |
|---|---|---|---|
| `given_random` | **your** `GDSC_Final_Dataset` files, used as-is (Stratified Random Pair Split, warm start, 70/15/15) | 169,425 / 36,306 / 36,305 | none |
| `unseen_cell` | extra: union of your files regrouped by cell line, 80/10/10 | 193,022 / 24,372 / 24,642 | 97 cell lines |
| `unseen_drug` | extra: union of your files regrouped by drug, 80/10/10 | 191,187 / 26,002 / 24,847 | 29 drugs |

Cold start uses the mean embedding over trained entities sharing the same
`tcga_desc` (cells) / `pathway_name` (drugs), falling back to the global mean.
193 of 194 held-out cell lines and 58 of 59 held-out drugs found a group peer;
one of each fell back to the global mean.

## Model × split × metric (test set)

| split | model | RMSE ↓ | MAE ↓ | R² ↑ | Pearson/drug ↑ | Spearman/drug ↑ |
|---|---|---|---|---|---|---|
| given_random | global mean | 2.7631 | 2.0980 | −0.0000 | n/a | n/a |
| given_random | per-drug mean | 1.4677 | 1.1075 | 0.7179 | n/a | n/a |
| given_random | additive cell+drug | 1.1750 | 0.8712 | 0.8192 | 0.6375 | 0.6266 |
| given_random | **NeuMF** | **0.8922** | **0.6559** | **0.8957** | **0.7784** | **0.7660** |
| unseen_cell | global mean | 2.7810 | 2.1278 | −0.0020 | n/a | n/a |
| unseen_cell | per-drug mean | 1.5227 | 1.1324 | 0.6996 | n/a | n/a |
| unseen_cell | additive cell+drug | 1.5242 | 1.1334 | 0.6990 | n/a | n/a |
| unseen_cell | **NeuMF** | **1.3869** | **1.0178** | **0.7508** | **0.4437** | **0.4222** |
| unseen_drug | global mean | 2.4333 | 1.9982 | −0.0864 | n/a | n/a |
| unseen_drug | per-drug mean | 2.4333 | 1.9982 | −0.0864 | n/a | n/a |
| unseen_drug | **additive cell+drug** | **2.2638** | **1.8737** | **0.0597** | 0.6658 | 0.6562 |
| unseen_drug | NeuMF | 2.6858 | 1.9845 | −0.3235 | **0.7027** | **0.6923** |

`n/a` = the model predicts a constant within each drug, so a per-drug
correlation is undefined. For `unseen_cell` the additive model also collapses
to a constant per drug, because a held-out cell line has `b_cell = 0`.

In-sample (training-set) R²: additive 0.8230 / 0.8220 / 0.8297;
NeuMF 0.9450 / 0.8427 / 0.9328.

## Did the deep model beat the additive baseline?

**Yes on two splits, no on the third.**

- **Your split (warm start): yes, clearly.** R² 0.8957 vs 0.8192, RMSE down 24%
  (1.175 → 0.892), per-drug Spearman 0.766 vs 0.627. The additive baseline's
  in-sample R² here is 0.8230, consistent with the 0.82 figure you had.
- **Unseen cell line: yes, modestly.** R² 0.7508 vs 0.6990, RMSE 1.387 vs 1.524.
  Note the additive model has no cell-line information at all here, so this is a
  low bar. NeuMF stopped improving at epoch 1 — validation RMSE rose from then on,
  so almost none of what it learns about cell lines generalises to new ones.
- **Unseen drug: no — it loses, and badly.** R² −0.3235 vs the additive model's
  0.0597, and worse than simply predicting the global mean (−0.0864). RMSE 2.686
  vs 2.264.

The unseen-drug failure is a **calibration** failure, not a ranking failure:
NeuMF's per-drug Pearson (0.7027) and Spearman (0.6923) are the best of any model
on that split. It still ranks cell lines correctly *within* a new drug, but puts
the drug's overall potency level in the wrong place, because the imputed
`b_drug` and drug embedding — averaged over same-pathway drugs — do not recover
the new drug's actual potency. The scatter plot shows this directly: the cloud is
compressed and shifted off the diagonal. A squared-error metric punishes that
offset heavily, hence the negative R².

Practical reading: this model is usable for filling in missing cell-line/drug
pairs and, with care, for new cell lines. It is **not** usable for predicting
absolute IC50 of a drug it has never seen — for that it would need actual drug
structure features (fingerprints/descriptors) rather than a learned ID embedding.

## Files

- `src/neumf.py` — model
- `src/data_splits.py` — loading, index maps, split construction
- `src/baselines.py` — global mean, per-drug mean, ridge additive model
- `src/metrics.py` — RMSE / MAE / R² / per-drug correlations
- `src/train.py` — training driver (`python src/train.py`)
- `src/regen_figures.py` — rebuild figures without retraining
- `results/metrics.json`, `results/train_log.txt`, `results/artifacts.npz`
- `figures/training_curves.png`, `pred_vs_actual.png`, `split_comparison.png`,
  `per_drug_rmse.png`
