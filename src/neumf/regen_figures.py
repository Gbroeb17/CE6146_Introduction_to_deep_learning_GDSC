"""Rebuild the figures from the saved metrics/artifacts, without retraining."""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figures import make_all_figures  # noqa: E402

ROOT = os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")

metrics = json.load(open(os.path.join(RES, "metrics.json")))
npz = np.load(os.path.join(RES, "artifacts.npz"))

results = {}
for split in metrics:
    hist = {k.split("hist_")[1]: npz[k] for k in npz.files
            if k.startswith(f"{split}__hist_")}
    results[split] = {
        "metrics": metrics[split]["metrics"],
        "sizes": metrics[split]["sizes"],
        "history": hist,
        "preds": {k: npz[f"{split}__{k}"] for k in ("y_true", "y_pred", "drug")},
    }

make_all_figures(results, FIG)
print("regenerated figures in", FIG)
