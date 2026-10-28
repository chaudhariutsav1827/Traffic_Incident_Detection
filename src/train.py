"""Train one frame classifier (accident vs normal) on the clean TAD training frames.

Both models must be trained with identical settings, so only --model changes:
    python src/train.py --model yolov8n-cls.pt
    python src/train.py --model yolo11n-cls.pt

Training-time augmentation is kept deliberately mild, and the two augmentations
that imitate our test-time degradations are switched off:
  - random erasing (it is an occlusion augmentation)
  - RandAugment (it includes brightness and contrast changes)
so the robustness test measures models that never saw degraded images.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. yolov8n-cls.pt or yolo11n-cls.pt")
    ap.add_argument("--data", default="data/tad_cls")
    ap.add_argument("--epochs", type=int, default=30)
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
        erasing=0.0, auto_augment=None,      # no occlusion / brightness augmentation
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,     # no colour or brightness jitter
        scale=0.5,                           # random crop keeps at least half the frame
        project=str(Path("runs/train").resolve()), name=name, exist_ok=True,
    )


if __name__ == "__main__":
    main()
