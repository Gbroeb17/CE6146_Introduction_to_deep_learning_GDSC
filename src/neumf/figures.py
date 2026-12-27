"""Figures: training curves, predicted vs actual, and cross-split comparison."""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {"given_random": "#2b6cb0", "unseen_cell": "#c05621", "unseen_drug": "#2f855a"}
NICE = {"given_random": "Provided split\n(warm start)",
        "unseen_cell": "Unseen\ncell line",
        "unseen_drug": "Unseen\ndrug"}


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def training_curves(results, out):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        h = r["history"]
        ep = np.arange(len(h["train_loss"]))
        ax.plot(ep, h["train_loss"], label="train Huber", color=PALETTE[name], lw=1.8)
        ax.plot(ep, h["val_loss"], label="val Huber", color=PALETTE[name],
                lw=1.8, ls="--", alpha=0.8)
        ax2 = ax.twinx()
        ax2.plot(ep, h["val_rmse"], label="val RMSE", color="#718096", lw=1.2, alpha=0.9)
        ax2.set_ylabel("val RMSE", color="#718096", fontsize=9)
        ax2.spines[["top"]].set_visible(False)
        best = int(np.argmin(h["val_rmse"]))
        ax.axvline(best, color="#a0aec0", lw=1, ls=":")
        ax.annotate(f"best ep {best}", (best, ax.get_ylim()[1]), fontsize=8,
                    ha="left", va="top", color="#4a5568")
        ax.set_title(NICE[name].replace("\n", " "), fontsize=11)
        ax.set_xlabel("epoch"); ax.set_ylabel("Huber loss")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        _style(ax)
    fig.suptitle("NeuMF training curves", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "training_curves.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def pred_vs_actual(results, out):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        yt, yp = r["preds"]["y_true"], r["preds"]["y_pred"]
        m = r["metrics"]["NeuMF"]["test"]
        ax.hexbin(yt, yp, gridsize=55, cmap="Blues", bins="log", mincnt=1, linewidths=0)
        lo = float(min(yt.min(), yp.min())); hi = float(max(yt.max(), yp.max()))
        ax.plot([lo, hi], [lo, hi], color="#e53e3e", lw=1.2, ls="--")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(f"{NICE[name].replace(chr(10), ' ')}\n"
                     f"RMSE {m['RMSE']:.3f} · R² {m['R2']:.3f}", fontsize=10.5)
        ax.set_xlabel("actual ln(IC50)"); ax.set_ylabel("predicted ln(IC50)")
        _style(ax)
    fig.suptitle("NeuMF predictions vs actual (test set)", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "pred_vs_actual.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def split_comparison(results, out):
    metrics = ["RMSE", "MAE", "R2", "Pearson_per_drug", "Spearman_per_drug"]
    labels = ["RMSE ↓", "MAE ↓", "R² ↑", "Pearson/drug ↑", "Spearman/drug ↑"]
    models = ["global_mean", "per_drug_mean", "additive_cell_drug", "NeuMF"]
    mnames = ["global mean", "per-drug mean", "additive cell+drug", "NeuMF"]
    colors = ["#cbd5e0", "#a0aec0", "#718096", "#2b6cb0"]

    splits = list(results.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.0 * len(metrics), 4.6),
                             squeeze=False)
    x = np.arange(len(splits)); w = 0.2
    for ax, met, lab in zip(axes[0], metrics, labels):
        for i, (mod, col) in enumerate(zip(models, colors)):
            vals = [results[s]["metrics"][mod]["test"][met] for s in splits]
            ax.bar(x + (i - 1.5) * w, vals, w, label=mnames[i], color=col,
                   edgecolor="white", linewidth=0.6)
            for xi, v in zip(x, vals):
                if not np.isfinite(v):
                    ax.annotate("n/a", (xi + (i - 1.5) * w, 0), fontsize=7,
                                rotation=90, ha="center", va="bottom", color="#a0aec0")
        ax.set_xticks(x)
        ax.set_xticklabels([NICE[s] for s in splits], fontsize=8.5)
        ax.set_title(lab, fontsize=11)
        if met in ("R2", "Pearson_per_drug", "Spearman_per_drug"):
            ax.axhline(0, color="#4a5568", lw=0.8)
        _style(ax)
    axes[0][0].legend(frameon=False, fontsize=8.5, loc="best")
    fig.suptitle("Model × split × metric (test set)", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "split_comparison.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def residual_by_drug(results, out):
    fig, axes = plt.subplots(1, len(results), figsize=(4.8 * len(results), 4.0),
                             squeeze=False)
    for ax, (name, r) in zip(axes[0], results.items()):
        yt, yp, dd = r["preds"]["y_true"], r["preds"]["y_pred"], r["preds"]["drug"]
        per = []
        for d in np.unique(dd):
            m = dd == d
            if m.sum() >= 5:
                per.append(np.sqrt(np.mean((yp[m] - yt[m]) ** 2)))
        ax.hist(per, bins=30, color=PALETTE[name], alpha=0.85, edgecolor="white")
        ax.axvline(np.median(per), color="#e53e3e", lw=1.2, ls="--",
                   label=f"median {np.median(per):.3f}")
        ax.set_title(NICE[name].replace("\n", " "), fontsize=11)
        ax.set_xlabel("per-drug RMSE"); ax.set_ylabel("number of drugs")
        ax.legend(frameon=False, fontsize=9)
        _style(ax)
    fig.suptitle("NeuMF per-drug test RMSE distribution", fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "per_drug_rmse.png"), dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_all_figures(results, out):
    os.makedirs(out, exist_ok=True)
    training_curves(results, out)
    pred_vs_actual(results, out)
    split_comparison(results, out)
    residual_by_drug(results, out)
