"""Hyperparameter tuning for the v1 NeuMF model (warm-start split only).

Three greedy stages, 10 experiments.  Every run uses the user's own provided
split (given_random / warm start), seed 42, and is selected on validation RMSE
at the best epoch.

Nothing in results/, results_v2*/, results_ablation/ or results_valmetrics/ is
read or written.  src/train.py and src/neumf.py are imported but not modified.

Output: results_tuning/tuning_results.json  (list of dicts, rewritten after
        every experiment so an interrupted run still leaves data)
        results_tuning/tuning_summary.txt
        results_tuning/tuning_log.txt

Run:  .venv\\Scripts\\python.exe -I src\\tune.py
      .venv\\Scripts\\python.exe -I src\\tune.py --smoke   (2 epochs, sanity)
"""

import argparse
import copy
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
from metrics import regression_metrics                     # noqa: E402
from neumf import NeuMF                                    # noqa: E402

ROOT = os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results_tuning")
SEED = 42

BASE = {
    "lr": 1e-3,
    "batch_size": 1024,
    "gmf_dim": 32,
    "mlp_dim": 64,
    "dropout": 0.2,
    "loss": "huber",
    "weight_decay": 1e-5,
    "scheduler": True,
    "max_epochs": 200,
    "patience": 10,
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loss(name):
    return nn.HuberLoss(delta=1.0) if name == "huber" else nn.MSELoss()


@torch.no_grad()
def predict(model, c, d, batch_size=8192):
    model.eval()
    out = []
    for i in range(0, len(c), batch_size):
        out.append(model(torch.from_numpy(c[i:i + batch_size]),
                         torch.from_numpy(d[i:i + batch_size])).numpy())
    return np.concatenate(out) if out else np.array([])


def run_experiment(exp_id, stage, changed, cfg, tr, va, te, n_cells, n_drugs, log):
    set_seed()
    t0 = time.time()

    model = NeuMF(n_cells, n_drugs, gmf_dim=cfg["gmf_dim"], mlp_dim=cfg["mlp_dim"],
                  dropout=cfg["dropout"], mu=float(tr["y"].mean()))
    opt = torch.optim.Adam(model.param_groups(weight_decay=cfg["weight_decay"]),
                           lr=cfg["lr"])
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=5, min_lr=1e-6)
        if cfg["scheduler"] else None)
    loss_fn = make_loss(cfg["loss"])

    tds = TensorDataset(torch.from_numpy(tr["c"]), torch.from_numpy(tr["d"]),
                        torch.from_numpy(tr["y"]))
    loader = DataLoader(tds, batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    best_rmse, best_state, best_epoch, bad = float("inf"), None, -1, 0
    epochs_run = 0

    log(f"\n--- {exp_id} (stage {stage}) : {changed} ---")
    log(f"    cfg: {json.dumps(cfg)}")

    for epoch in range(cfg["max_epochs"]):
        model.train()
        tot, nb = 0.0, 0
        for cc, dd, yy in loader:
            opt.zero_grad()
            loss = loss_fn(model(cc, dd), yy)
            loss.backward()
            opt.step()
            tot += loss.item(); nb += 1
        epochs_run = epoch + 1

        vp = predict(model, va["c"], va["d"])
        val_rmse = float(np.sqrt(np.mean((vp - va["y"]) ** 2)))
        if sched is not None:
            sched.step(val_rmse)

        if val_rmse < best_rmse - 1e-5:
            best_rmse, best_epoch, bad = val_rmse, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1

        if epoch % 10 == 0 or bad == 0:
            log(f"    epoch {epoch:3d}  train {tot / max(nb, 1):.4f}  "
                f"val RMSE {val_rmse:.4f}  lr {opt.param_groups[0]['lr']:.2e}"
                f"{'  *' if bad == 0 else ''}")
        if bad >= cfg["patience"]:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_m = regression_metrics(va["y"], predict(model, va["c"], va["d"]))
    test_m = regression_metrics(te["y"], predict(model, te["c"], te["d"]))
    secs = round(time.time() - t0, 1)

    log(f"    best epoch {best_epoch} / {epochs_run} run   "
        f"VAL RMSE {val_m['RMSE']:.4f} MAE {val_m['MAE']:.4f} R2 {val_m['R2']:.4f}   "
        f"TEST RMSE {test_m['RMSE']:.4f} MAE {test_m['MAE']:.4f} R2 {test_m['R2']:.4f}"
        f"   [{secs}s]")

    return {
        "exp": exp_id, "stage": stage, "changed": changed,
        "config": copy.deepcopy(cfg),
        "best_epoch": best_epoch, "epochs_run": epochs_run,
        "val_RMSE": val_m["RMSE"], "val_MAE": val_m["MAE"], "val_R2": val_m["R2"],
        "test_RMSE": test_m["RMSE"], "test_MAE": test_m["MAE"], "test_R2": test_m["R2"],
        "seconds": secs,
    }


def write_outputs(results, path_json, path_txt):
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    lines = ["NeuMF hyperparameter tuning - warm start split (given_random), seed 42",
             "Selection metric: validation RMSE at best epoch",
             "",
             f"{'exp':>6} {'stage':>5}  {'changed':<34} {'valRMSE':>8} {'valMAE':>7} "
             f"{'valR2':>7} {'testRMSE':>9} {'testMAE':>8} {'testR2':>7} "
             f"{'bestEp':>6} {'epochs':>6} {'secs':>7}"]
    for r in results:
        lines.append(f"{r['exp']:>6} {r['stage']:>5}  {r['changed']:<34} "
                     f"{r['val_RMSE']:>8.4f} {r['val_MAE']:>7.4f} {r['val_R2']:>7.4f} "
                     f"{r['test_RMSE']:>9.4f} {r['test_MAE']:>8.4f} {r['test_R2']:>7.4f} "
                     f"{r['best_epoch']:>6} {r['epochs_run']:>6} {r['seconds']:>7.1f}")
    if results:
        best = min(results, key=lambda r: r["val_RMSE"])
        base = next((r for r in results if r["exp"] == "exp01"), None)
        lines += ["", f"best so far: {best['exp']} ({best['changed']}) "
                      f"val RMSE {best['val_RMSE']:.4f}"]
        if base:
            d = (base["val_RMSE"] - best["val_RMSE"]) / base["val_RMSE"] * 100
            lines.append(f"improvement over exp01 ({base['val_RMSE']:.4f}): {d:.2f}%")
        lines += ["", "best config:", json.dumps(best["config"], indent=2)]
    with open(path_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="2-epoch sanity check, writes to results_tuning/smoke_*")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "smoke_" if args.smoke else ""
    logf = open(os.path.join(OUT_DIR, f"{suffix}tuning_log.txt"), "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    set_seed()

    tr_df, va_df, te_df, full = ds.load_raw()
    cell_idx, drug_idx, _, _ = ds.build_index(full)
    n_cells, n_drugs = len(cell_idx), len(drug_idx)

    def pack(df):
        c, d, y = ds.encode(df, cell_idx, drug_idx)
        return {"c": c, "d": d, "y": y}

    tr, va, te = pack(tr_df), pack(va_df), pack(te_df)
    log(f"dataset: {len(full)} rows, {n_cells} cell lines, {n_drugs} drugs")
    log(f"split: {len(tr['y'])}/{len(va['y'])}/{len(te['y'])} "
        f"({ds.split_config()['split_method']}, "
        f"{ds.split_config()['prediction_setting']})")

    def cfg_with(**kw):
        c = dict(BASE); c.update(kw)
        if args.smoke:
            c["max_epochs"] = 2
        return c

    path_json = os.path.join(OUT_DIR, f"{suffix}tuning_results.json")
    path_txt = os.path.join(OUT_DIR, f"{suffix}tuning_summary.txt")
    results = []

    def go(exp_id, stage, changed, cfg):
        r = run_experiment(exp_id, stage, changed, cfg, tr, va, te,
                           n_cells, n_drugs, log)
        results.append(r)
        write_outputs(results, path_json, path_txt)
        return r

    if args.smoke:
        go("exp01", 1, "baseline", cfg_with())
        go("exp09", 3, "loss = MSE", cfg_with(loss="mse"))
        go("exp10", 3, "no LR scheduler", cfg_with(scheduler=False))
        log("\nsmoke test finished")
        logf.close()
        return

    # ---- Stage 1: learning rate / batch size -----------------------------
    log("\n==================== STAGE 1: learning rate / batch size ===========")
    s1 = [go("exp01", 1, "baseline (lr 1e-3, batch 1024)", cfg_with()),
          go("exp02", 1, "lr 5e-4", cfg_with(lr=5e-4)),
          go("exp03", 1, "lr 2e-3", cfg_with(lr=2e-3)),
          go("exp04", 1, "batch 512", cfg_with(batch_size=512))]
    b1 = min(s1, key=lambda r: r["val_RMSE"])
    log(f"\n>>> stage 1 best: {b1['exp']} ({b1['changed']}) "
        f"val RMSE {b1['val_RMSE']:.4f}")
    lr1, bs1 = b1["config"]["lr"], b1["config"]["batch_size"]

    # ---- Stage 2: embedding capacity -------------------------------------
    log("\n==================== STAGE 2: embedding capacity ===================")
    s2 = [go("exp05", 2, "GMF 16 / MLP 32",
             cfg_with(lr=lr1, batch_size=bs1, gmf_dim=16, mlp_dim=32)),
          go("exp06", 2, "GMF 64 / MLP 128",
             cfg_with(lr=lr1, batch_size=bs1, gmf_dim=64, mlp_dim=128))]
    b2 = min(s2 + [b1], key=lambda r: r["val_RMSE"])
    log(f"\n>>> stage 2 best: {b2['exp']} ({b2['changed']}) "
        f"val RMSE {b2['val_RMSE']:.4f}")
    gmf2, mlp2 = b2["config"]["gmf_dim"], b2["config"]["mlp_dim"]

    keep = dict(lr=lr1, batch_size=bs1, gmf_dim=gmf2, mlp_dim=mlp2)

    # ---- Stage 3: regularisation and loss --------------------------------
    log("\n==================== STAGE 3: regularisation / loss ================")
    s3 = [go("exp07", 3, "dropout 0.1", cfg_with(dropout=0.1, **keep)),
          go("exp08", 3, "dropout 0.3", cfg_with(dropout=0.3, **keep)),
          go("exp09", 3, "loss = MSE", cfg_with(loss="mse", **keep)),
          go("exp10", 3, "no LR scheduler", cfg_with(scheduler=False, **keep))]
    b3 = min(s3 + [b2], key=lambda r: r["val_RMSE"])
    log(f"\n>>> stage 3 best: {b3['exp']} ({b3['changed']}) "
        f"val RMSE {b3['val_RMSE']:.4f}")

    base = results[0]
    log(f"\n==================== FINAL ====================")
    log(f"baseline exp01 val RMSE {base['val_RMSE']:.4f}")
    log(f"best     {b3['exp']}  val RMSE {b3['val_RMSE']:.4f}  "
        f"({(base['val_RMSE'] - b3['val_RMSE']) / base['val_RMSE'] * 100:.2f}% better)")
    log(f"best config: {json.dumps(b3['config'])}")
    log(f"\nwrote {path_json}\nwrote {path_txt}")
    logf.close()


if __name__ == "__main__":
    main()
