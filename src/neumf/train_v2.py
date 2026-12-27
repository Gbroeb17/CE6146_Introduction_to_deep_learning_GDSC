"""NeuMF v2 training run: drug side information + drug dropout.

Same data, same splits, same optimiser settings as src/train.py. The model is
NeuMFSide (src/neumf_v2.py), whose drug tower also reads a per-drug feature
vector (putative_target multi-hot + pathway one-hot, src/drug_features.py), and
training randomly zeroes the ID embeddings of a fraction of the drugs in each
batch so the side-information path has to carry those predictions.

Results go to results_v2/ and figures_v2/; v1 outputs are left untouched.

Primary result  : the user's own stratified random pair split (warm start),
                  used exactly as provided.
Extra analysis  : unseen cell line / unseen drug cold-start splits, built by
                  regrouping the union of the provided files 80/10/10.

Training: Huber loss (delta=1.0), Adam lr 1e-3, ReduceLROnPlateau,
batch 1024, early stopping patience 10, weight decay 1e-5 on embeddings only.
"""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_splits as ds                                   # noqa: E402
from baselines import BASELINES                            # noqa: E402
from metrics import evaluate                               # noqa: E402
from neumf_v2 import NeuMFSide                              # noqa: E402
from drug_features import build_drug_features, feature_report  # noqa: E402

ROOT = os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# GDSC_V2_TAG lets an ablation write elsewhere than the main v2 outputs.
_TAG = os.environ.get("GDSC_V2_TAG", "")
FIG_DIR = os.path.join(ROOT, "figures_v2" + _TAG)
RES_DIR = os.path.join(ROOT, "results_v2" + _TAG)
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def make_loader(c, d, y, batch_size=1024, shuffle=False):
    tds = TensorDataset(torch.from_numpy(c), torch.from_numpy(d), torch.from_numpy(y))
    gen = torch.Generator().manual_seed(SEED)
    return DataLoader(tds, batch_size=batch_size, shuffle=shuffle,
                      generator=gen if shuffle else None, drop_last=False)


@torch.no_grad()
def predict(model, c, d, batch_size=8192):
    model.eval()
    out = []
    for i in range(0, len(c), batch_size):
        cc = torch.from_numpy(c[i:i + batch_size])
        dd = torch.from_numpy(d[i:i + batch_size])
        out.append(model(cc, dd).numpy())
    return np.concatenate(out) if out else np.array([])


def train_neumf(split_name, tr, va, te, n_cells, n_drugs,
                cell_group, drug_group, drug_feat=None, drug_dropout=0.3,
                max_epochs=200, patience=10, log=print):
    set_seed()
    mu = float(tr["y"].mean())
    model = NeuMFSide(n_cells, n_drugs, drug_feat, mu=mu, drug_dropout=drug_dropout)

    opt = torch.optim.Adam(model.param_groups(weight_decay=1e-5), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=5, min_lr=1e-6)
    loss_fn = nn.HuberLoss(delta=1.0)
    loader = make_loader(tr["c"], tr["d"], tr["y"], 1024, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "val_rmse": [], "lr": []}
    best_rmse, best_state, bad, best_epoch = float("inf"), None, 0, -1

    for epoch in range(max_epochs):
        model.train()
        tot, nb = 0.0, 0
        for cc, dd, yy in loader:
            opt.zero_grad()
            loss = loss_fn(model(cc, dd), yy)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        train_loss = tot / max(nb, 1)

        vp = predict(model, va["c"], va["d"])
        val_rmse = float(np.sqrt(np.mean((vp - va["y"]) ** 2)))
        val_loss = float(nn.HuberLoss(delta=1.0)(torch.from_numpy(vp),
                                                 torch.from_numpy(va["y"])))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_rmse)
        history["lr"].append(opt.param_groups[0]["lr"])
        sched.step(val_rmse)

        if val_rmse < best_rmse - 1e-5:
            best_rmse, best_epoch, bad = val_rmse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 5 == 0 or bad == 0:
            log(f"  [{split_name}] epoch {epoch:3d}  train {train_loss:.4f}  "
                f"val RMSE {val_rmse:.4f}  lr {opt.param_groups[0]['lr']:.2e}"
                f"{'  *' if bad == 0 else ''}")
        if bad >= patience:
            log(f"  [{split_name}] early stop at epoch {epoch} "
                f"(best epoch {best_epoch}, val RMSE {best_rmse:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # cold-start imputation for entities absent from training
    cold = {}
    known_cells = torch.from_numpy(np.unique(tr["c"]))
    known_drugs = torch.from_numpy(np.unique(tr["d"]))
    cold["cell"] = model.impute_cold_start("cell", known_cells, cell_group)
    cold["drug"] = model.impute_cold_start("drug", known_drugs, drug_group)

    return model, history, best_epoch, cold


def run_split(split_name, tr_df, va_df, te_df, idx, drug_feat=None,
              drug_dropout=0.3, log=print):
    cell_idx, drug_idx, cell_group, drug_group = idx
    n_cells, n_drugs = len(cell_idx), len(drug_idx)

    def pack(df):
        c, d, y = ds.encode(df, cell_idx, drug_idx)
        return {"c": c, "d": d, "y": y}

    tr, va, te = pack(tr_df), pack(va_df), pack(te_df)
    log(f"\n=== split: {split_name} ===")
    log(f"  rows train/val/test: {len(tr['y'])}/{len(va['y'])}/{len(te['y'])}")
    log(f"  train cells {len(np.unique(tr['c']))}/{n_cells}, "
        f"drugs {len(np.unique(tr['d']))}/{n_drugs}")
    log(f"  test cells unseen: {len(set(te['c']) - set(tr['c']))}, "
        f"drugs unseen: {len(set(te['d']) - set(tr['d']))}")

    rows = {}

    # ---- baselines --------------------------------------------------------
    for name, fn in BASELINES.items():
        f = fn(tr, n_cells, n_drugs)
        rows[name] = {
            "test": evaluate(te["y"], f(te["c"], te["d"]), te["d"]),
            "train_in_sample": evaluate(tr["y"], f(tr["c"], tr["d"]), tr["d"]),
        }
        log(f"  baseline {name:20s} test RMSE {rows[name]['test']['RMSE']:.4f}  "
            f"R2 {rows[name]['test']['R2']:.4f}  "
            f"(in-sample R2 {rows[name]['train_in_sample']['R2']:.4f})")

    # ---- NeuMF ------------------------------------------------------------
    t0 = time.time()
    model, history, best_epoch, cold = train_neumf(
        split_name, tr, va, te, n_cells, n_drugs, cell_group, drug_group,
        drug_feat=drug_feat, drug_dropout=drug_dropout, log=log)
    secs = time.time() - t0

    te_pred = predict(model, te["c"], te["d"])
    tr_pred = predict(model, tr["c"], tr["d"])
    rows["NeuMF_v2"] = {
        "test": evaluate(te["y"], te_pred, te["d"]),
        "train_in_sample": evaluate(tr["y"], tr_pred, tr["d"]),
        "best_epoch": best_epoch,
        "epochs_run": len(history["val_rmse"]),
        "train_seconds": round(secs, 1),
        "cold_start_imputed": {"cell": cold["cell"], "drug": cold["drug"]},
    }
    log(f"  NeuMF_v2             test RMSE {rows['NeuMF_v2']['test']['RMSE']:.4f}  "
        f"R2 {rows['NeuMF_v2']['test']['R2']:.4f}  "
        f"(in-sample R2 {rows['NeuMF_v2']['train_in_sample']['R2']:.4f})  [{secs:.0f}s]")

    return {"metrics": rows, "history": history,
            "preds": {"y_true": te["y"], "y_pred": te_pred, "drug": te["d"]},
            "sizes": {"train": len(tr["y"]), "val": len(va["y"]), "test": len(te["y"])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=list(ds.SPLITS.keys()))
    ap.add_argument("--drug-dropout", type=float, default=0.3)
    ap.add_argument("--min-target-drugs", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)
    logf = open(os.path.join(RES_DIR, "train_log.txt"), "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    set_seed()

    tr_df, va_df, te_df, full = ds.load_raw()
    idx = ds.build_index(full)
    log(f"dataset: {len(full)} rows, {len(idx[0])} cell lines, {len(idx[1])} drugs")
    log(f"provided split: {len(tr_df)}/{len(va_df)}/{len(te_df)} "
        f"({ds.split_config()['split_method']}, {ds.split_config()['prediction_setting']})")

    drug_feat, feat_names = build_drug_features(full, idx[1],
                                                min_drugs=args.min_target_drugs)
    rep = feature_report(drug_feat, feat_names)
    log(f"drug side features: {rep}")
    log(f"drug dropout: {args.drug_dropout}")

    results = {}
    for name in args.splits:
        a, b, c = ds.SPLITS[name](tr_df, va_df, te_df, full=full, seed=SEED)
        results[name] = run_split(name, a, b, c, idx, drug_feat=drug_feat,
                                  drug_dropout=args.drug_dropout, log=log)

    # ---- persist ----------------------------------------------------------
    summary = {k: {"metrics": v["metrics"], "sizes": v["sizes"]} for k, v in results.items()}
    summary["_config"] = {"drug_dropout": args.drug_dropout,
                          "min_target_drugs": args.min_target_drugs,
                          "drug_features": rep,
                          "feature_names": feat_names}
    with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    np.savez_compressed(os.path.join(RES_DIR, "artifacts.npz"),
                        **{f"{k}__{kk}": np.asarray(vv)
                           for k, v in results.items()
                           for kk, vv in {**v["preds"],
                                          **{f"hist_{h}": v["history"][h]
                                             for h in v["history"]}}.items()})
    log("\nwrote results/metrics.json and results/artifacts.npz")

    for v in results.values():                 # figures.py looks for a "NeuMF" key
        v["metrics"]["NeuMF"] = v["metrics"]["NeuMF_v2"]

    from figures import make_all_figures
    make_all_figures(results, FIG_DIR)
    log(f"wrote figures to {FIG_DIR}")
    logf.close()


if __name__ == "__main__":
    main()
