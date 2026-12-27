"""Two-panel actual-vs-predicted figure: scatter + hexbin density.

Layout follows the reference the user supplied:
  left   scatter of actual vs predicted, light blue, open markers
  right  hexbin of the same data, log-scaled colour, "Sample Count" colorbar
  both   red dashed "Ideal Prediction" diagonal, metric box top-left
  title  model name + "Test Set Predictions"

Usage:
    python src/figure_pred_density.py                      # results_v2 -> figures_v2
    python src/figure_pred_density.py --results results    # v1
    python src/figure_pred_density.py --splits given_random
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import regression_metrics                    # noqa: E402

ROOT = os.environ.get("NEUMF_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SPLIT_LABEL = {
    "given_random": "Warm Start (provided split)",
    "unseen_cell": "Unseen Cell Line",
    "unseen_drug": "Unseen Drug",
}


def panel_common(ax, lo, hi, m, title):
    ax.plot([lo, hi], [lo, hi], "r--", lw=2, label="Ideal Prediction", zorder=5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual LN_IC50", fontsize=13)
    ax.set_ylabel("Predicted LN_IC50", fontsize=13)
    ax.set_title(title, fontsize=15, pad=10)
    ax.grid(True, alpha=0.3, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(0.03, 0.97,
            f"RMSE = {m['RMSE']:.4f}\nMAE = {m['MAE']:.4f}\n"
            f"R\u00b2 = {m['R2']:.4f}\nN = {m['N']:,}",
            transform=ax.transAxes, va="top", ha="left", fontsize=13,
            bbox=dict(boxstyle="square,pad=0.5", facecolor="white",
                      edgecolor="black", linewidth=1.2))
    ax.legend(loc="lower right", fontsize=12, framealpha=1.0)


def make_figure(y_true, y_pred, model_name, subtitle, out_path, gridsize=50):
    m = regression_metrics(y_true, y_pred)
    m["N"] = len(y_true)

    pad = 0.4
    lo = float(min(y_true.min(), y_pred.min())) - pad
    hi = float(max(y_true.max(), y_pred.max())) + pad

    fig, axes = plt.subplots(1, 2, figsize=(19, 8.6))

    axes[0].scatter(y_true, y_pred, s=14, facecolors="none", edgecolors="#6ba3d6",
                    linewidths=0.6, alpha=0.35, zorder=3)
    panel_common(axes[0], lo, hi, m, "Actual vs. Predicted - Scatter Plot")

    hb = axes[1].hexbin(y_true, y_pred, gridsize=gridsize, cmap="viridis",
                        norm=LogNorm(vmin=1), mincnt=1, extent=(lo, hi, lo, hi),
                        linewidths=0.2, zorder=3)
    panel_common(axes[1], lo, hi, m, "Actual vs. Predicted - Density Plot")
    cb = fig.colorbar(hb, ax=axes[1], pad=0.02)
    cb.set_label("Sample Count", fontsize=13)

    title = f"{model_name} - Test Set Predictions"
    if subtitle:
        title += f"\n{subtitle}"
    fig.suptitle(title, fontsize=21, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.94 if subtitle else 0.96))
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_v2")
    ap.add_argument("--figures", default=None,
                    help="output dir; defaults to results dir with 'results' -> 'figures'")
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--gridsize", type=int, default=50)
    args = ap.parse_args()

    res_dir = os.path.join(ROOT, args.results)
    fig_dir = os.path.join(ROOT, args.figures) if args.figures else \
        os.path.join(ROOT, args.results.replace("results", "figures", 1))
    os.makedirs(fig_dir, exist_ok=True)

    npz = np.load(os.path.join(res_dir, "artifacts.npz"))
    splits = args.splits or sorted({k.split("__")[0] for k in npz.files})

    model_name = args.model_name or (
        "NeuMF" if args.results == "results" else "NeuMF + Target Multi-Hot + Drug Dropout")

    for s in splits:
        y_true = npz[f"{s}__y_true"]
        y_pred = npz[f"{s}__y_pred"]
        out = os.path.join(fig_dir, f"pred_density_{s}.png")
        m = make_figure(y_true, y_pred, model_name, SPLIT_LABEL.get(s, s), out,
                        gridsize=args.gridsize)
        print(f"{out}  RMSE {m['RMSE']:.4f}  MAE {m['MAE']:.4f}  "
              f"R2 {m['R2']:.4f}  N {m['N']:,}")


if __name__ == "__main__":
    main()
