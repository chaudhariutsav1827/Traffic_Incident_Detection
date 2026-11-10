"""Evaluate every model on every test condition with identical settings.

Metrics are computed here, not taken from the library, with "accident" as the
positive class:
  frame level: accuracy, precision, recall, F1, false-positive rate
  video level: a video is called an accident when at least 60% of its frames
               are predicted accident (the rule used in the TAD paper)
  speed:       ms per frame and FPS (model inference only, batch size 1)

Writes results/results.csv with one row per (model, condition) plus the drop
against that model's own clean baseline.

Usage:
    python src/evaluate.py --weights yolov8n=runs/train/yolov8n-cls/weights/best.pt \
                                     yolo11n=runs/train/yolo11n-cls/weights/best.pt
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ultralytics import YOLO

METRICS = ["accuracy", "precision", "recall", "f1", "video_accuracy", "video_f1"]
POSITIVE = "accident"


def binary_metrics(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    tp, fp = int((pred & truth).sum()), int((pred & ~truth).sum())
    fn, tn = int((~pred & truth).sum()), int((~pred & ~truth).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": (tp + tn) / len(truth), "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def predict_folder(model, test_dir, args):
    """Returns a DataFrame: file, video, truth (bool), p_accident, ms."""
    pos = [k for k, v in model.names.items() if v == POSITIVE][0]
    rows = []
    for cls_dir in sorted(p for p in Path(test_dir).iterdir() if p.is_dir()):
        for r in model.predict(str(cls_dir), stream=True, imgsz=args.imgsz, batch=1,
                               device=args.device, verbose=False):
            name = Path(r.path).stem
            rows.append({"file": name, "video": name.rsplit("_f", 1)[0],
                         "truth": cls_dir.name == POSITIVE,
                         "p_accident": float(r.probs.data[pos]), "ms": r.speed["inference"]})
    return pd.DataFrame(rows)


def evaluate(model, test_dir, args):
    df = predict_folder(model, test_dir, args)
    df["pred"] = df.p_accident >= args.threshold
    out = binary_metrics(df.pred, df.truth)
    vid = df.groupby("video").agg(truth=("truth", "first"), share=("pred", "mean"))
    v = binary_metrics(vid.share >= args.video_share, vid.truth)
    out.update({"video_accuracy": v["accuracy"], "video_precision": v["precision"],
                "video_recall": v["recall"], "video_f1": v["f1"]})
    ms = float(df.ms.iloc[10:].median())        # skip the first frames (GPU warm-up)
    out.update({"ms_per_frame": ms, "fps": 1000 / ms, "frames": len(df), "videos": len(vid)})
    return out, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help="name=path/to/best.pt ...")
    ap.add_argument("--degraded", default="data/degraded")
    ap.add_argument("--out", default="results/results.csv")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threshold", type=float, default=0.5, help="frame is accident if p >= this")
    ap.add_argument("--video-share", type=float, default=0.6, help="TAD paper's video rule")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    root = Path(args.degraded)
    conds = sorted(p.name for p in root.iterdir() if p.is_dir())
    if "clean" not in conds:
        raise SystemExit("run src/degrade.py first (no clean condition found)")
    conds = ["clean"] + [c for c in conds if c != "clean"]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for spec in args.weights:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        for cond in conds:
            m, df = evaluate(model, root / cond, args)
            rows.append({"model": name, "condition": cond, **m})
            preds.append(df.assign(model=name, condition=cond))
            print(f"{name:10s} {cond:10s} acc={m['accuracy']:.3f} F1={m['f1']:.3f} "
                  f"video_acc={m['video_accuracy']:.3f} {m['ms_per_frame']:.1f} ms")

    df = pd.DataFrame(rows)
    clean = df[df.condition == "clean"].set_index("model")
    for k in METRICS:
        base = df.model.map(clean[k])
        df[f"{k}_drop"] = base - df[k]                    # absolute points lost
        df[f"{k}_drop_pct"] = 100 * (base - df[k]) / base  # relative to clean
    df.to_csv(out, index=False)
    pd.concat(preds).to_csv(out.with_name("predictions.csv"), index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
