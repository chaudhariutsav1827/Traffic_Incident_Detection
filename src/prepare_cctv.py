"""Convert the CCTV accident detection dataset (parquet) to YOLO format.

Source: https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection
(CC0; originally a Roboflow Universe dataset). Each row holds a 640 x 640 image
and COCO-style boxes [x, y, width, height] in pixels with a class per box:
0 = accident, 1 = non_accident. The dataset's own train / validation / test
split is kept.

YOLO wants one .txt per image, one line per box: `class cx cy w h`, normalised.

Usage:
    python src/prepare_cctv.py
"""
import argparse
import hashlib
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

NAMES = {0: "accident", 1: "non_accident"}
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def to_yolo(box, w, h):
    """COCO [x, y, bw, bh] in pixels -> (cx, cy, bw, bh) normalised, clipped to the image."""
    x1, y1 = max(0.0, box[0]), max(0.0, box[1])
    x2, y2 = min(float(w), box[0] + box[2]), min(float(h), box[1] + box[3])
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw/cctv_hf")
    ap.add_argument("--out", default="data/cctv_yolo")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out).resolve()
    hashes = {}                                   # image content hash -> split, to detect leakage
    for hf_split, split in SPLITS.items():
        img_dir, lbl_dir = out / "images" / split, out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        n_img, boxes, dropped, dup_other = 0, Counter(), 0, 0
        for f in sorted(src.glob(f"{hf_split}-*.parquet")):
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    raw = row["image"]["bytes"]
                    digest = hashlib.md5(raw).hexdigest()
                    if hashes.setdefault(digest, split) != split:
                        dup_other += 1
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                    w, h = img.size
                    lines = []
                    for box, cls in zip(row["objects"]["bbox"], row["objects"]["category"]):
                        y = to_yolo(box, w, h)
                        if y is None:
                            dropped += 1
                            continue
                        lines.append("%d %.6f %.6f %.6f %.6f" % (cls, *y))
                        boxes[NAMES[cls]] += 1
                    stem = f"{split}_{n_img:05d}"
                    img.save(img_dir / f"{stem}.jpg", quality=95)
                    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    n_img += 1
        print(f"{split}: {n_img} images, boxes {dict(boxes)}, dropped boxes {dropped}, "
              f"exact duplicates of another split {dup_other}")

    cfg = {"path": str(out), "train": "images/train", "val": "images/val",
           "test": "images/test", "names": NAMES}
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("saved", out / "data.yaml")


if __name__ == "__main__":
    main()
