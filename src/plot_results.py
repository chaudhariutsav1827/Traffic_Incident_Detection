"""Plot metric-vs-degradation-level curves from results/results.csv.

Usage:
    python src/plot_results.py --csv results/det/results.csv --metric map50
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# panel title -> ordered (condition, x label); clean is the first point of each
PANELS = {
    "Resolution (scale)": [("clean", "100%"), ("res_75", "75%"), ("res_50", "50%"), ("res_25", "25%")],
    "Illumination (brightness factor)": [("illum_0.4", "x0.4"), ("illum_0.7", "x0.7"),
                                         ("clean", "x1.0"), ("illum_1.4", "x1.4")],
    "Occlusion (area covered)": [("clean", "0%"), ("occ_10", "10%"), ("occ_20", "20%"), ("occ_30", "30%")],
}
LABELS = {"map50": "mAP@50", "map50_95": "mAP@50:95", "f1": "F1", "precision": "Precision",
          "recall": "Recall", "accident_ap50": "AP@50, accident class",
          "accident_f1": "F1, accident class", "accident_recall": "Recall, accident class",
          "ms_inference": "Inference time (ms / frame)", "accuracy": "Accuracy"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/results.csv")
    ap.add_argument("--metric", default="map50", help="any numeric column of the csv")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, (title, steps) in zip(axes, PANELS.items()):
        for model, g in df.groupby("model"):
            vals = g.set_index("condition")[args.metric]
            ax.plot([lbl for _, lbl in steps], [vals.get(c) for c, _ in steps],
                    marker="o", label=model)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(LABELS.get(args.metric, args.metric))
    axes[0].legend()
    fig.tight_layout()
    out = Path(args.csv).with_name(f"degradation_{args.metric}.png")
    fig.savefig(out, dpi=200)
    print("saved", out)


if __name__ == "__main__":
    main()
