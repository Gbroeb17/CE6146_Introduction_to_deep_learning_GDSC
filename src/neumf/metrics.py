"""Evaluation metrics: RMSE, MAE, R2, and per-drug Pearson/Spearman averages."""

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def per_drug_correlations(y_true, y_pred, drug_idx, min_n=5):
    """Pearson/Spearman computed within each drug, then averaged over drugs."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    drug_idx = np.asarray(drug_idx)

    pear, spear = [], []
    for d in np.unique(drug_idx):
        m = drug_idx == d
        if m.sum() < min_n:
            continue
        yt, yp = y_true[m], y_pred[m]
        if np.std(yt) < 1e-12 or np.std(yp) < 1e-12:
            continue
        pear.append(pearsonr(yt, yp)[0])
        spear.append(spearmanr(yt, yp)[0])

    return {
        "Pearson_per_drug": float(np.mean(pear)) if pear else float("nan"),
        "Spearman_per_drug": float(np.mean(spear)) if spear else float("nan"),
        "n_drugs_scored": len(pear),
    }


def evaluate(y_true, y_pred, drug_idx):
    out = regression_metrics(y_true, y_pred)
    out.update(per_drug_correlations(y_true, y_pred, drug_idx))
    return out
