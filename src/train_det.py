"""Train one detector on the clean training split.

Both models must be trained with identical settings, so only --model changes:
    python src/train_det.py --model yolov8n.pt
    python src/train_det.py --model yolo11n.pt

Colour / brightness jitter is switched off so the models never see anything like
the test-time illumination degradation during training. Mosaic and random scale
(Ultralytics defaults, also used by Xu et al. 2025) are kept.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. yolov8n.pt or yolo11n.pt")
    ap.add_argument("--data", default="data/cctv_yolo/data.yaml")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    name = args.name or Path(args.model).stem
    YOLO(args.model).train(
        data=str(Path(args.data).resolve()),
        epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
        seed=args.seed, deterministic=True,
        device=args.device, workers=args.workers,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,     # no colour or brightness jitter
        project=str(Path("runs/train").resolve()), name=name, exist_ok=True,
    )


if __name__ == "__main__":
    main()
