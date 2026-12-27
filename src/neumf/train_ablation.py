"""Branch ablation for the NeuMF model.

Four variants, all sharing the hyperparameters of src/train.py:

  bias        : mu + b_cell + b_drug                      (no interaction term)
  bias+GMF    : bias + element-wise product branch (32 d)
  bias+MLP    : bias + MLP branch (16 d)
  full        : bias + GMF + MLP                          (= v1 NeuMF)

Splits: the provided warm-start split and the unseen cell line split.
The unseen drug split is deliberately excluded.

Writes results_ablation/metrics.json, results_ablation/train_log.txt and
figures_ablation/ablation_branches.png. Nothing in results/ or results_v2*/
is touched.

Run:  .venv\\Scripts\\python.exe -I src\\train_ablation.py
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_splits as ds                                   # noqa: E402
from baselines import BASELINES                            # noqa: E402
from metrics import evaluate                               # noqa: E402
from train import make_loader, predict, set_seed, SEED     # noqa: E402

ROOT = os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES_DIR = os.path.join(ROOT, "results_ablation")
FIG_DIR = os.path.join(ROOT, "figures_ablation")

VARIANTS = [
    ("bias", False, False),
    ("bias+GMF", True, False),
    ("bias+MLP", False, True),
    ("full", True, True),
]
SPLITS = ["given_random", "unseen_cell"]


class NeuMFAblate(nn.Module):
    """src/neumf.py's NeuMF with the GMF and MLP branches switchable."""

    def __init__(self, n_cells, n_drugs, use_gmf=True, use_mlp=True,
                 gmf_dim=32, mlp_dim=64, dropout=0.2, mu=0.0):
        super().__init__()
        self.n_cells, self.n_drugs = n_cells, n_drugs
        self.use_gmf, self.use_mlp = use_gmf, use_mlp

        # ---- bias branch (always on) ---------------------------------------
        self.mu = nn.Parameter(torch.tensor(float(mu)), requires_grad=False)
        self.b_cell = nn.Embedding(n_cells, 1)
        self.b_drug = nn.Embedding(n_drugs, 1)
        nn.init.zeros_(self.b_cell.weight)
        nn.init.zeros_(self.b_drug.weight)

        embs = []
        fusion_in = 0

        if use_gmf:
            self.p_cell = nn.Embedding(n_cells, gmf_dim)
            self.q_drug = nn.Embedding(n_drugs, gmf_dim)
            embs += [self.p_cell, self.q_drug]
            fusion_in += gmf_dim

        if use_mlp:
            self.p_cell_mlp = nn.Embedding(n_cells, mlp_dim)
            self.q_drug_mlp = nn.Embedding(n_drugs, mlp_dim)
            embs += [self.p_cell_mlp, self.q_drug_mlp]
            self.mlp = nn.Sequential(
                nn.Linear(2 * mlp_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(32, 16), nn.ReLU(),
            )
            fusion_in += 16

        for emb in embs:
            nn.init.normal_(emb.weight, std=0.01)

        if fusion_in:
            self.fusion = nn.Linear(fusion_in, 1)
            nn.init.zeros_(self.fusion.bias)
        else:
            self.fusion = None

    def forward(self, cell_idx, drug_idx):
        parts = []
        if self.use_gmf:
            parts.append(self.p_cell(cell_idx) * self.q_drug(drug_idx))
        if self.use_mlp:
            parts.append(self.mlp(torch.cat([self.p_cell_mlp(cell_idx),
                                             self.q_drug_mlp(drug_idx)], dim=1)))
        bias = self.mu + self.b_cell(cell_idx).squeeze(1) + self.b_drug(drug_idx).squeeze(1)
        if not parts:
            return bias
        return bias + self.fusion(torch.cat(parts, dim=1)).squeeze(1)

    def param_groups(self, weight_decay=1e-5):
        emb = []
        for name in ("p_cell", "q_drug", "p_cell_mlp", "q_drug_mlp"):
            t = getattr(self, name, None)
            if t is not None:
                emb.append(t.weight)
        emb_ids = {id(p) for p in emb}
        rest = [p for p in self.parameters()
                if p.requires_grad and id(p) not in emb_ids]
        groups = [{"params": rest, "weight_decay": 0.0}]
        if emb:
            groups.insert(0, {"params": emb, "weight_decay": weight_decay})
        return groups

    @torch.no_grad()
    def impute_cold_start(self, side, known_idx, groups):
        """Same group-mean imputation as src/neumf.py, over whichever
        embedding tables this variant actually has."""
        if side == "cell":
            names, n = ("b_cell", "p_cell", "p_cell_mlp"), self.n_cells
        else:
            names, n = ("b_drug", "q_drug", "q_drug_mlp"), self.n_drugs
        tables = [getattr(self, nm) for nm in names if getattr(self, nm, None) is not None]

        known = set(int(i) for i in known_idx)
        unknown = [i for i in range(n) if i not in known]
        if not unknown:
            return 0, 0

        known_list = sorted(known)
        by_group = {}
        for i in known_list:
            by_group.setdefault(groups[i], []).append(i)

        n_group, n_global = 0, 0
        for i in unknown:
            peers = by_group.get(groups[i])
            if peers:
                src, n_group = peers, n_group + 1
            else:
                src, n_global = known_list, n_global + 1
            for t in tables:
                t.weight[i] = t.weight[src].mean(dim=0)
        return n_group, n_global


def train_variant(tag, tr, va, te, n_cells, n_drugs, cell_group, drug_group,
                  use_gmf, use_mlp, max_epochs=200, patience=10, log=print):
    set_seed()
    model = NeuMFAblate(n_cells, n_drugs, use_gmf=use_gmf, use_mlp=use_mlp,
                        mu=float(tr["y"].mean()))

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
        if epoch % 10 == 0:
            log(f"    [{tag}] epoch {epoch:3d}  train {train_loss:.4f}  "
                f"val RMSE {val_rmse:.4f}  lr {opt.param_groups[0]['lr']:.2e}")
        if bad >= patience:
            break

    log(f"    [{tag}] stopped at epoch {epoch} "
        f"(best epoch {best_epoch}, val RMSE {best_rmse:.4f})")
    if best_state is not None:
        model.load_state_dict(best_state)

    cold = {
        "cell": model.impute_cold_start("cell", torch.from_numpy(np.unique(tr["c"])), cell_group),
        "drug": model.impute_cold_start("drug", torch.from_numpy(np.unique(tr["d"])), drug_group),
    }
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, history, best_epoch, best_rmse, cold, n_par


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    logf = open(os.path.join(RES_DIR, "train_log.txt"), "w", encoding="utf-8")

    def log(msg=""):
        print(msg, flush=True)
        logf.write(str(msg) + "\n")
        logf.flush()

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))
    set_seed()

    tr_df, va_df, te_df, full = ds.load_raw()
    idx = ds.build_index(full)
    cell_idx, drug_idx, cell_group, drug_group = idx
    n_cells, n_drugs = len(cell_idx), len(drug_idx)
    log(f"dataset: {len(full)} rows, {n_cells} cell lines, {n_drugs} drugs")
    log(f"branch ablation, variants: {[v[0] for v in VARIANTS]}")
    log(f"splits: {SPLITS}  (unseen_drug excluded)")

    out = {}
    for split in SPLITS:
        a, b, c = ds.SPLITS[split](tr_df, va_df, te_df, full=full, seed=SEED)

        def pack(df):
            cc, dd, yy = ds.encode(df, cell_idx, drug_idx)
            return {"c": cc, "d": dd, "y": yy}

        tr, va, te = pack(a), pack(b), pack(c)
        log(f"\n=== split: {split} ===")
        log(f"  rows train/val/test: {len(tr['y'])}/{len(va['y'])}/{len(te['y'])}")

        rows = {}
        for name, fn in BASELINES.items():
            f = fn(tr, n_cells, n_drugs)
            rows[name] = {"test": evaluate(te["y"], f(te["c"], te["d"]), te["d"]),
                          "train_in_sample": evaluate(tr["y"], f(tr["c"], tr["d"]), tr["d"])}
            log(f"  baseline {name:20s} test RMSE {rows[name]['test']['RMSE']:.4f}  "
                f"R2 {rows[name]['test']['R2']:.4f}")

        for tag, use_gmf, use_mlp in VARIANTS:
            t0 = time.time()
            model, hist, best_epoch, best_val, cold, n_par = train_variant(
                tag, tr, va, te, n_cells, n_drugs, cell_group, drug_group,
                use_gmf, use_mlp, log=log)
            secs = time.time() - t0
            te_pred = predict(model, te["c"], te["d"])
            tr_pred = predict(model, tr["c"], tr["d"])
            rows[tag] = {
                "test": evaluate(te["y"], te_pred, te["d"]),
                "train_in_sample": evaluate(tr["y"], tr_pred, tr["d"]),
                "best_epoch": best_epoch,
                "best_val_rmse": best_val,
                "epochs_run": len(hist["val_rmse"]),
                "train_seconds": round(secs, 1),
                "n_parameters": n_par,
                "use_gmf": use_gmf, "use_mlp": use_mlp,
                "cold_start_imputed": {"cell": cold["cell"], "drug": cold["drug"]},
            }
            log(f"  {tag:10s} test RMSE {rows[tag]['test']['RMSE']:.4f}  "
                f"R2 {rows[tag]['test']['R2']:.4f}  "
                f"Pearson/drug {rows[tag]['test']['Pearson_per_drug']:.4f}  "
                f"({n_par:,} params, {secs:.0f}s)")

        out[split] = {"metrics": rows,
                      "sizes": {"train": len(tr["y"]), "val": len(va["y"]),
                                "test": len(te["y"])}}

    with open(os.path.join(RES_DIR, "metrics.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    log(f"\nwrote {os.path.join(RES_DIR, 'metrics.json')}")

    # ---- summary table + figure -------------------------------------------
    log("\n=== summary (test set) ===")
    for split in SPLITS:
        log(f"\n{split}")
        log(f"  {'variant':12s} {'RMSE':>8s} {'MAE':>8s} {'R2':>8s} {'Pear/drug':>10s} {'params':>10s}")
        for tag, _, _ in VARIANTS:
            m = out[split]["metrics"][tag]
            t = m["test"]
            log(f"  {tag:12s} {t['RMSE']:8.4f} {t['MAE']:8.4f} {t['R2']:8.4f} "
                f"{t['Pearson_per_drug']:10.4f} {m['n_parameters']:10,d}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tags = [v[0] for v in VARIANTS]
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, key, lab in zip(axs, ["RMSE", "R2", "Pearson_per_drug"],
                                ["RMSE (lower better)", "R2 (higher better)",
                                 "Pearson/drug (higher better)"]):
            w = 0.35
            for gi, split in enumerate(SPLITS):
                vals = [out[split]["metrics"][t]["test"][key] for t in tags]
                ax.bar(np.arange(len(tags)) + (gi - 0.5) * w, vals, w, label=split)
            ax.set_xticks(np.arange(len(tags)))
            ax.set_xticklabels(tags, rotation=15)
            ax.set_title(lab)
            ax.grid(axis="y", alpha=0.3)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axs[0].legend(frameon=False, fontsize=8)
        fig.suptitle("NeuMF branch ablation (test set)")
        fig.tight_layout()
        p = os.path.join(FIG_DIR, "ablation_branches.png")
        fig.savefig(p, dpi=150)
        log(f"wrote {p}")
    except Exception as e:                                  # pragma: no cover
        log(f"figure skipped: {e}")

    logf.close()


if __name__ == "__main__":
    main()
