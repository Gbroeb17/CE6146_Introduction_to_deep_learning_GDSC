"""Recover validation-set MAE and R2 for the v1 NeuMF runs.

The original run (results/) only logged validation RMSE and Huber loss per
epoch, and artifacts.npz only stores test-set predictions, so val MAE / R2
cannot be computed from the saved files. No checkpoint was saved either.

This script re-runs training with the identical seed, model and schedule,
but additionally records validation MAE and R2 at every epoch, then reports
the values at the best epoch (the epoch whose val RMSE was the minimum --
exactly the checkpoint the original run restored).

It writes only to results_valmetrics/ and never touches results/.

Usage:  python src/eval_val.py [--splits given_random unseen_cell]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_splits as ds                                        # noqa: E402
from metrics import evaluate, regression_metrics                # noqa: E402
from neumf import NeuMF                                         # noqa: E402
from train import SEED, make_loader, predict, set_seed          # noqa: E402

ROOT = os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results_valmetrics")

# recorded values from the original run (results/), for verification
RECORDED = {
    "given_random": {"best_epoch": 24, "epochs_run": 35, "val_rmse": 0.8850,
                     "test": {"MAE": 0.6559, "RMSE": 0.8922, "R2": 0.8957}},
    "unseen_cell": {"best_epoch": 1, "epochs_run": 12, "val_rmse": 1.4595,
                    "test": {"MAE": 1.0178, "RMSE": 1.3869, "R2": 0.7508}},
    "unseen_drug": {"best_epoch": 15, "epochs_run": 26, "val_rmse": 2.2584,
                    "test": {"MAE": 1.9845, "RMSE": 2.6858, "R2": -0.3235}},
}


def train_with_val_metrics(split_name, tr, va, n_cells, n_drugs,
                           max_epochs=200, patience=10, log=print):
    """Identical to train.train_neumf, plus per-epoch val MAE and R2."""
    set_seed()
    mu = float(tr["y"].mean())
    model = NeuMF(n_cells, n_drugs, mu=mu)

    opt = torch.optim.Adam(model.param_groups(weight_decay=1e-5), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=5, min_lr=1e-6)
    loss_fn = nn.HuberLoss(delta=1.0)
    loader = make_loader(tr["c"], tr["d"], tr["y"], 1024, shuffle=True)

    history = {"train_loss": [], "val_loss": [], "val_rmse": [],
               "val_mae": [], "val_r2": [], "lr": []}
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
        vm = regression_metrics(va["y"], vp)          # <-- the added part

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_rmse)
        history["val_mae"].append(vm["MAE"])
        history["val_r2"].append(vm["R2"])
        history["lr"].append(opt.param_groups[0]["lr"])
        sched.step(val_rmse)

        if val_rmse < best_rmse - 1e-5:
            best_rmse, best_epoch, bad = val_rmse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if epoch % 5 == 0 or bad == 0:
            log(f"  [{split_name}] epoch {epoch:3d}  train {train_loss:.4f}  "
                f"val RMSE {val_rmse:.4f}  val MAE {vm['MAE']:.4f}  "
                f"val R2 {vm['R2']:.4f}  lr {opt.param_groups[0]['lr']:.2e}"
                f"{'  *' if bad == 0 else ''}")
        if bad >= patience:
            log(f"  [{split_name}] early stop at epoch {epoch} "
                f"(best epoch {best_epoch}, val RMSE {best_rmse:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_epoch


def run(split_name, idx, tr_df, va_df, te_df, log=print):
    cell_idx, drug_idx, cell_group, drug_group = idx
    n_cells, n_drugs = len(cell_idx), len(drug_idx)

    def pack(df):
        c, d, y = ds.encode(df, cell_idx, drug_idx)
        return {"c": c, "d": d, "y": y}

    tr, va, te = pack(tr_df), pack(va_df), pack(te_df)
    log(f"\n=== split: {split_name} ===")
    log(f"  rows train/val/test: {len(tr['y'])}/{len(va['y'])}/{len(te['y'])}")

    t0 = time.time()
    model, history, best_epoch = train_with_val_metrics(
        split_name, tr, va, n_cells, n_drugs, log=log)
    secs = time.time() - t0

    # validation metrics at the restored best epoch, taken from the history
    # (the per-epoch val predictions are made before cold-start imputation,
    #  exactly as in the original run, so these match the logged val RMSE)
    val_best = {"RMSE": history["val_rmse"][best_epoch],
                "MAE": history["val_mae"][best_epoch],
                "R2": history["val_r2"][best_epoch]}

    # test metrics, after cold-start imputation, as in the original run
    model.impute_cold_start("cell", torch.from_numpy(np.unique(tr["c"])), cell_group)
    model.impute_cold_start("drug", torch.from_numpy(np.unique(tr["d"])), drug_group)
    te_pred = predict(model, te["c"], te["d"])
    tr_pred = predict(model, tr["c"], tr["d"])
    test_m = evaluate(te["y"], te_pred, te["d"])
    train_m = evaluate(tr["y"], tr_pred, tr["d"])

    rec = RECORDED.get(split_name, {})
    log(f"\n  --- {split_name}: best epoch {best_epoch} "
        f"(recorded {rec.get('best_epoch')}), epochs run {len(history['val_rmse'])} "
        f"(recorded {rec.get('epochs_run')}) ---")
    log(f"  VAL   MAE {val_best['MAE']:.4f}  RMSE {val_best['RMSE']:.4f}  "
        f"R2 {val_best['R2']:.4f}   (recorded val RMSE {rec.get('val_rmse')})")
    log(f"  TEST  MAE {test_m['MAE']:.4f}  RMSE {test_m['RMSE']:.4f}  "
        f"R2 {test_m['R2']:.4f}")
    if rec:
        log(f"  TEST recorded  MAE {rec['test']['MAE']}  RMSE {rec['test']['RMSE']}  "
            f"R2 {rec['test']['R2']}")
        deltas = {k: round(test_m[k] - rec["test"][k], 6) for k in ("MAE", "RMSE", "R2")}
        log(f"  TEST delta (rerun - recorded): {deltas}")
    log(f"  [{secs:.0f}s]")

    return {"best_epoch": best_epoch,
            "epochs_run": len(history["val_rmse"]),
            "val_at_best_epoch": val_best,
            "test": test_m,
            "train_in_sample": train_m,
            "recorded": rec,
            "history": history,
            "sizes": {"train": len(tr["y"]), "val": len(va["y"]), "test": len(te["y"])},
            "train_seconds": round(secs, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["given_random", "unseen_cell"])
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    logf = open(os.path.join(OUT_DIR, "eval_val_log.txt"), "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    set_seed()

    tr_df, va_df, te_df, full = ds.load_raw()
    idx = ds.build_index(full)
    log(f"dataset: {len(full)} rows, {len(idx[0])} cell lines, {len(idx[1])} drugs")

    out = {}
    for name in args.splits:
        a, b, c = ds.SPLITS[name](tr_df, va_df, te_df, full=full, seed=SEED)
        out[name] = run(name, idx, a, b, c, log=log)

    with open(os.path.join(OUT_DIR, "val_metrics.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    log(f"\nwrote {os.path.join(OUT_DIR, 'val_metrics.json')}")
    logf.close()


if __name__ == "__main__":
    main()
