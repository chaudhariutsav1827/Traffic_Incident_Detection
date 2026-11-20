"""Phase II: robustness training set (occlusion + low light).

Copies data/cctv_yolo to data/cctv_yolo_aug. In the *train* split only, each
image is (seeded, per image) left clean, darkened, or occluded with equal
probability, so the set keeps the same size and the same number of training
steps as Phase I. Val and test are copied unchanged (clean).

    clean     1/3
    dark      1/3   intensity x U(0.3, 0.8)          (Phase I worst: x0.4)
    occluded  1/3   U(0.10, 0.35) of area, 4 boxes    (Phase I worst: 30%)

Levels are drawn from ranges, not the exact Phase I test levels, so the test
conditions are not seen verbatim in training. Labels are unchanged (no
degradation moves objects); an occluder may hide part of a box, as in real
CCTV.

Usage:
    python src/make_aug_dataset.py --src data/cctv_yolo --out data/cctv_yolo_aug
"""
import argparse
import shutil
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from degrade import change_illumination, occlude

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cctv_yolo")
    ap.add_argument("--out", default="data/cctv_yolo_aug")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out).resolve()
    for split in ("val", "test"):
        for kind in ("images", "labels"):
            shutil.copytree(src / kind / split, out / kind / split, dirs_exist_ok=True)
    shutil.copytree(src / "labels" / "train", out / "labels" / "train", dirs_exist_ok=True)

    log = []
    imgs = sorted(p for p in (src / "images" / "train").rglob("*") if p.suffix.lower() in IMG_EXTS)
    for p in imgs:
        rng = np.random.default_rng([args.seed, zlib.crc32(p.name.encode())])
        img = cv2.imread(str(p))
        choice = int(rng.integers(0, 3))
        if choice == 0:
            kind, level = "clean", None
        elif choice == 1:
            kind, level = "dark", float(rng.uniform(0.3, 0.8))
            img = change_illumination(img, level)
        else:
            kind, level = "occluded", float(rng.uniform(0.10, 0.35))
            img, level = occlude(img, level, rng)
        dst = out / "images" / "train" / p.relative_to(src / "images" / "train")
        dst.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        log.append({"image": p.name, "aug": kind, "level": level})

    cfg = yaml.safe_load((src / "data.yaml").read_text())
    cfg["path"] = str(out)
    (out / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    df = pd.DataFrame(log)
    df.to_csv(out / "aug_log.csv", index=False)
    print(df.aug.value_counts().to_string())
    print("saved", out)


if __name__ == "__main__":
    main()
