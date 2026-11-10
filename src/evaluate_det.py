"""Evaluate every detector on every test condition with identical settings.

Writes results/det/results.csv with one row per (model, condition): precision,
recall, F1, mAP@50, mAP@50:95 over both classes, the same for the "accident"
class alone, speed, and the drop against that model's own clean baseline.

Usage:
    python src/evaluate_det.py --weights yolov8n=runs/train/yolov8n/weights/best.pt \
                                         yolo11n=runs/train/yolo11n/weights/best.pt
"""
import argparse
from pathlib import Path

import pandas as pd
from ultralytics import YOLO

METRICS = ["precision", "recall", "f1", "map50", "map50_95", "accident_ap50", "accident_f1"]


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(model, data_yaml, args):
    m = model.val(
        data=str(data_yaml), split="test", imgsz=args.imgsz, batch=args.batch,
        conf=args.conf, iou=args.iou, device=args.device, workers=args.workers,
        plots=False, verbose=False, project=str(Path("runs/val").resolve()), name="tmp", exist_ok=True,
    )
    p, r = float(m.box.mp), float(m.box.mr)
    out = {"precision": p, "recall": r, "f1": f1(p, r),
           "map50": float(m.box.map50), "map50_95": float(m.box.map)}
    acc = [i for i, c in enumerate(m.box.ap_class_index) if m.names[int(c)] == "accident"]
    if acc:
        i = acc[0]
        ap, ar = float(m.box.p[i]), float(m.box.r[i])
        out.update({"accident_precision": ap, "accident_recall": ar, "accident_f1": f1(ap, ar),
                    "accident_ap50": float(m.box.ap50[i]), "accident_ap50_95": float(m.box.ap[i])})
    infer = m.speed["inference"]
    total = sum(m.speed[k] for k in ("preprocess", "inference", "postprocess"))
    out.update({"ms_inference": infer, "ms_total": total,
                "fps_inference": 1000 / infer, "fps_total": 1000 / total})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help="name=path/to/best.pt ...")
    ap.add_argument("--degraded", default="data/degraded_det")
    ap.add_argument("--out", default="results/det/results.csv")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1, help="1 gives per-frame latency")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.degraded)
    conds = sorted(p.parent.name for p in root.glob("*/data.yaml"))
    if "clean" not in conds:
        raise SystemExit("run src/degrade.py first (no clean condition found)")
    conds = ["clean"] + [c for c in conds if c != "clean"]

    rows = []
    for spec in args.weights:
        name, path = spec.split("=", 1)
        model = YOLO(path)
        # throwaway pass: the first run on a GPU is slower and would bias the clean timing
        evaluate(model, (root / "clean" / "data.yaml").resolve(), args)
        for cond in conds:
            row = {"model": name, "condition": cond,
                   **evaluate(model, (root / cond / "data.yaml").resolve(), args)}
            rows.append(row)
            print(f"{name:10s} {cond:10s} mAP50={row['map50']:.3f} "
                  f"accident_AP50={row.get('accident_ap50', float('nan')):.3f} "
                  f"F1={row['f1']:.3f} {row['ms_inference']:.1f} ms")

    df = pd.DataFrame(rows)
    clean = df[df.condition == "clean"].set_index("model")
    for k in METRICS:
        if k in df:
            base = df.model.map(clean[k])
            df[f"{k}_drop"] = base - df[k]                    # absolute points lost
            df[f"{k}_drop_pct"] = 100 * (base - df[k]) / base  # relative to clean
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
