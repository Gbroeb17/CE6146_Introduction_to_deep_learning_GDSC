"""Data loading, index mapping and split construction for the GDSC NeuMF run."""

import json
import os
import numpy as np
import pandas as pd

# Override with the GDSC_DATA_DIR environment variable (folder holding
# train.csv / validation.csv / test.csv / split_config.json).
DATA_DIR = os.environ.get(
    "GDSC_DATA_DIR",
    os.path.join(os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                 "data", "GDSC_Final_Dataset"))

CELL_KEY = "cell_line_name"
DRUG_KEY = "drug_id"
TARGET = "ln_ic50"
CELL_GROUP = "tcga_desc"       # TCGA_DESC
DRUG_GROUP = "pathway_name"    # TARGET_PATHWAY


def load_raw():
    """Load the user's pre-split files and return (train, val, test, full)."""
    tr = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    va = pd.read_csv(os.path.join(DATA_DIR, "validation.csv"))
    te = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    full = pd.concat([tr, va, te], ignore_index=True)
    return tr, va, te, full


def build_index(full):
    """Stable entity -> integer index maps over the complete dataset."""
    cells = sorted(full[CELL_KEY].astype(str).unique())
    drugs = sorted(full[DRUG_KEY].unique())
    cell_idx = {c: i for i, c in enumerate(cells)}
    drug_idx = {d: i for i, d in enumerate(drugs)}

    cell_group = [None] * len(cells)
    for c, g in full.groupby(CELL_KEY)[CELL_GROUP].agg(
            lambda s: s.mode().iloc[0] if len(s.mode()) else "UNKNOWN").items():
        cell_group[cell_idx[str(c)]] = str(g)
    drug_group = [None] * len(drugs)
    for d, g in full.groupby(DRUG_KEY)[DRUG_GROUP].agg(
            lambda s: s.mode().iloc[0] if len(s.mode()) else "UNKNOWN").items():
        drug_group[drug_idx[d]] = str(g)

    return cell_idx, drug_idx, cell_group, drug_group


def encode(df, cell_idx, drug_idx):
    c = df[CELL_KEY].astype(str).map(cell_idx).to_numpy(np.int64)
    d = df[DRUG_KEY].map(drug_idx).to_numpy(np.int64)
    y = df[TARGET].to_numpy(np.float32)
    return c.copy(), d.copy(), y.copy()


def split_given(tr, va, te, **_):
    """The user's own stratified random pair split (warm start), used as-is."""
    return tr, va, te


def _entity_split(full, key, seed, ratios=(0.8, 0.1, 0.1)):
    rng = np.random.default_rng(seed)
    ents = np.array(sorted(full[key].astype(str).unique()))
    rng.shuffle(ents)
    n = len(ents)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    sets = (set(ents[:n_tr]), set(ents[n_tr:n_tr + n_va]), set(ents[n_tr + n_va:]))
    k = full[key].astype(str)
    return [full[k.isin(s)].reset_index(drop=True) for s in sets]


def split_unseen_cell(tr, va, te, full=None, seed=42):
    return _entity_split(full, CELL_KEY, seed)


def split_unseen_drug(tr, va, te, full=None, seed=42):
    return _entity_split(full, DRUG_KEY, seed)


SPLITS = {
    "given_random": split_given,
    "unseen_cell": split_unseen_cell,
    "unseen_drug": split_unseen_drug,
}


def split_config():
    with open(os.path.join(DATA_DIR, "split_config.json")) as f:
        return json.load(f)
