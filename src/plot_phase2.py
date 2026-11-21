"""Phase II figures.

1. results/phase2/robustness_base_vs_aug.png
   mAP@50 per test condition: Phase I models vs occlusion/low-light trained models.
2. results/phase2/video_sweep_f1.png
   Video-level F1 on the tune videos vs confidence threshold, one line per K-of-N rule.

Usage:
    python src/plot_phase2.py
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["clean", "res_75", "res_50", "res_25", "illum_1.4", "illum_0.7", "illum_0.4",
         "occ_10", "occ_20", "occ_30"]


def robustness(base_csv, aug_csv, out, metric):
    base, aug = pd.read_csv(base_csv), pd.read_csv(aug_csv)
    models = list(dict.fromkeys(base.model))
    fig, axes = plt.subplots(1, len(models), figsize=(6.5 * len(models), 4.2), sharey=True)
    axes = [axes] if len(models) == 1 else axes
    for ax, m in zip(axes, models):
        b = base[base.model == m].set_index("condition").reindex(ORDER)[metric]
        a = aug[aug.model == f"{m}_aug"].set_index("condition").reindex(ORDER)[metric]
        x = range(len(ORDER))
        ax.bar([i - 0.2 for i in x], b, 0.4, label="Phase I (clean training)", color="#8a8f98")
        ax.bar([i + 0.2 for i in x], a, 0.4, label="Phase II (occlusion + low-light training)",
               color="#2f6fdf")
        ax.set_xticks(list(x), ORDER, rotation=40, ha="right")
        ax.set_title(m)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(metric)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def sweep(sweep_csv, out):
    df = pd.read_csv(sweep_csv)
    models = list(dict.fromkeys(df.model))
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), sharey=True)
    axes = [axes] if len(models) == 1 else axes
    for ax, m in zip(axes, models):
        d = df[(df.model == m) & (df.set == "tune")]
        for (n, k), g in d.groupby(["n", "k"]):
            ax.plot(g.conf, g.f1, label=f"{k}-of-{n}", lw=1.4)
        ax.set_title(m)
        ax.set_xlabel("confidence threshold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("video-level F1 (tune videos)")
    axes[-1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/det/results.csv")
    ap.add_argument("--aug", default="results/phase2/det_aug/results.csv")
    ap.add_argument("--sweep", default="results/phase2/video_sweep.csv")
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--metric", default="map50")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if Path(args.aug).exists():
        robustness(args.base, args.aug, out / f"robustness_base_vs_aug_{args.metric}.png",
                   args.metric)
    if Path(args.sweep).exists():
        sweep(args.sweep, out / "video_sweep_f1.png")


if __name__ == "__main__":
    main()
