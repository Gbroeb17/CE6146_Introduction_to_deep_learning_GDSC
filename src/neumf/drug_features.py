"""Drug-side side-information features built from columns already in the dataset.

Two blocks, concatenated per drug:

  1. putative_target multi-hot
     The column is a free-text list of protein targets separated by commas
     (also ';' or '/' in a few rows), e.g. "FLT3, JAK2, NTRK1, NTRK2, NTRK3".
     Tokens are normalised (trim, collapse inner spaces, upper-case) and kept
     when they appear in at least `min_drugs` distinct drugs, so one-off
     free-text descriptions do not each get their own dimension.
     Missing information is encoded explicitly, not silently as all-zeros:
       - the literal token "Unknown" (39 of 295 drugs, 27,872 rows, flagged by
         the dataset's own `target_missing` column) is never a feature column;
       - instead a dedicated `__TARGET_UNKNOWN__` indicator is set to 1;
       - a drug whose targets are all below the frequency threshold (free-text
         one-offs such as "G-quadruplex stabiliser") keeps a separate
         `__TARGET_RARE__` indicator, so "we know the target but it is unique
         to this drug" is not confused with "we do not know the target".

  2. pathway_name one-hot (24 levels), with its own `__PATHWAY_UNKNOWN__`
     indicator for blank/unknown values.

No external data is downloaded; everything comes from the provided CSVs.
"""

import re
import numpy as np

TARGET_COL = "putative_target"
PATHWAY_COL = "pathway_name"
UNKNOWN_TOKENS = {"UNKNOWN", "NOT DEFINED", "NONE", "NAN", ""}
SPLIT_RE = re.compile(r"[,;/]")


def _tokenise(value):
    """Split one putative_target cell into normalised target tokens."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    out = []
    for piece in SPLIT_RE.split(str(value)):
        tok = re.sub(r"\s+", " ", piece).strip().upper()
        if tok and tok not in UNKNOWN_TOKENS:
            out.append(tok)
    return out


def build_drug_features(full, drug_idx, min_drugs=2):
    """Return (features, names) with features shaped (n_drugs, n_features).

    full      : the concatenated dataframe (used only for its drug-level columns)
    drug_idx  : drug_id -> row index mapping, as built by data_splits.build_index
    min_drugs : minimum number of distinct drugs a target token must appear in
    """
    n_drugs = len(drug_idx)
    per_drug = full.drop_duplicates("drug_id").set_index("drug_id")

    # ---- collect tokens per drug -----------------------------------------
    tokens = [[] for _ in range(n_drugs)]
    pathways = ["" for _ in range(n_drugs)]
    for drug_id, i in drug_idx.items():
        if drug_id in per_drug.index:
            row = per_drug.loc[drug_id]
            tokens[i] = _tokenise(row.get(TARGET_COL))
            pw = row.get(PATHWAY_COL)
            pathways[i] = "" if pw is None or (isinstance(pw, float) and np.isnan(pw)) \
                else str(pw).strip()

    # ---- vocabulary: tokens seen in >= min_drugs drugs --------------------
    counts = {}
    for toks in tokens:
        for t in set(toks):
            counts[t] = counts.get(t, 0) + 1
    vocab = sorted(t for t, c in counts.items() if c >= min_drugs)
    tok_pos = {t: j for j, t in enumerate(vocab)}

    pw_vocab = sorted({p for p in pathways if p and p.upper() not in UNKNOWN_TOKENS})
    pw_pos = {p: j for j, p in enumerate(pw_vocab)}

    names = ([f"target::{t}" for t in vocab]
             + ["target::__TARGET_UNKNOWN__", "target::__TARGET_RARE__"]
             + [f"pathway::{p}" for p in pw_vocab] + ["pathway::__PATHWAY_UNKNOWN__"])

    n_t, n_p = len(vocab), len(pw_vocab)
    feats = np.zeros((n_drugs, len(names)), dtype=np.float32)

    for i in range(n_drugs):
        hit = [tok_pos[t] for t in set(tokens[i]) if t in tok_pos]
        for j in hit:
            feats[i, j] = 1.0
        if not tokens[i]:                             # literal "Unknown"
            feats[i, n_t] = 1.0
        elif not hit:                                 # known but all tokens rare
            feats[i, n_t + 1] = 1.0
        p = pathways[i]
        if p and p in pw_pos:
            feats[i, n_t + 2 + pw_pos[p]] = 1.0
        else:
            feats[i, n_t + 2 + n_p] = 1.0

    return feats, names


def feature_report(feats, names):
    n_t = sum(1 for n in names if n.startswith("target::")) - 2
    return {
        "n_drugs": int(feats.shape[0]),
        "n_features": int(feats.shape[1]),
        "n_target_tokens": int(n_t),
        "n_pathways": int(len(names) - n_t - 3),
        "drugs_target_unknown": int(feats[:, n_t].sum()),
        "drugs_target_rare_only": int(feats[:, n_t + 1].sum()),
        "drugs_pathway_unknown": int(feats[:, -1].sum()),
        "drugs_with_any_target_token": int((feats[:, :n_t].sum(axis=1) > 0).sum()),
        "mean_targets_per_drug": float(feats[:, :n_t].sum(axis=1).mean()),
    }
