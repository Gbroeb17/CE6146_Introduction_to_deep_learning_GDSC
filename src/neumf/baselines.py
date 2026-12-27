"""Baselines: global mean, per-drug mean, and an additive drug+cell-line model.

The additive model is mu + b_cell + b_drug fitted by ridge regression on
one-hot indicators (sparse normal equations), the classic reference that the
deep model has to beat.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr


def global_mean(train, n_cells, n_drugs):
    mu = float(train["y"].mean())
    return lambda c, d: np.full(len(c), mu, dtype=np.float64)


def per_drug_mean(train, n_cells, n_drugs):
    mu = float(train["y"].mean())
    means = np.full(n_drugs, mu, dtype=np.float64)
    df = train
    sums = np.bincount(df["d"], weights=df["y"], minlength=n_drugs)
    cnts = np.bincount(df["d"], minlength=n_drugs)
    seen = cnts > 0
    means[seen] = sums[seen] / cnts[seen]
    return lambda c, d: means[d]


def additive(train, n_cells, n_drugs, alpha=1.0):
    """mu + b_cell + b_drug, ridge-regularised least squares."""
    c, d, y = train["c"], train["d"], train["y"].astype(np.float64)
    n = len(y)
    mu = float(y.mean())
    resid = y - mu

    rows = np.repeat(np.arange(n), 2)
    cols = np.concatenate([c[:, None], n_cells + d[:, None]], axis=1).ravel()
    X = sparse.csr_matrix((np.ones(2 * n), (rows, cols)),
                          shape=(n, n_cells + n_drugs))
    # ridge via augmented system
    reg = sparse.identity(n_cells + n_drugs, format="csr") * np.sqrt(alpha)
    Xa = sparse.vstack([X, reg], format="csr")
    ya = np.concatenate([resid, np.zeros(n_cells + n_drugs)])
    b = lsqr(Xa, ya, atol=1e-10, btol=1e-10, iter_lim=5000)[0]

    bc, bd = b[:n_cells], b[n_cells:]
    return lambda cc, dd: mu + bc[cc] + bd[dd]


BASELINES = {
    "global_mean": global_mean,
    "per_drug_mean": per_drug_mean,
    "additive_cell_drug": additive,
}
