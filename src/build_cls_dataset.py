"""Turn the extracted frames into the fixed-size classification dataset.

Every frame is resized to 640 x 640 (the whole view is kept, not cropped: a
centre crop would cut off accidents near the edge of a wide CCTV frame).

    data/frames/<split>/<class>/*.jpg  ->  data/tad_cls/<split>/<class>/*.jpg

--min-height keeps only train/val videos at least that tall. In TAD almost every
normal video is 1080p CCTV while most accident videos are low-resolution internet
clips, so a model trained on everything can learn "low quality = accident".
Filtering to 1080p removes that shortcut. The test set is never filtered.

Usage:
    python src/build_cls_dataset.py
    python src/build_cls_dataset.py --min-height 1080 --out data/tad_cls_hd
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/frames")
    ap.add_argument("--out", default="data/tad_cls")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--min-height", type=int, default=0, help="train/val videos only")
    ap.add_argument("--splits", default="data/splits.csv")
    args = ap.parse_args()

    height = pd.read_csv(args.splits).set_index("video").height.to_dict()

    src, out = Path(args.src), Path(args.out)
    counts = {}
    for p in sorted(src.rglob("*.jpg")):
        rel = p.relative_to(src)
        video = p.stem.rsplit("_f", 1)[0]
        if rel.parts[0] != "test" and height[video] < args.min_height:
            continue
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.resize(cv2.imread(str(p)), (args.size, args.size), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        key = "/".join(rel.parts[:2])
        counts[key] = counts.get(key, 0) + 1
    for k, v in sorted(counts.items()):
        print(f"{v:6d}  {k}")


if __name__ == "__main__":
    main()
