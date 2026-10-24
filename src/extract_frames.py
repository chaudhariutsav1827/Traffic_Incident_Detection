"""Split TAD by video and extract frames.

Split (no video ever appears in two sets, so no frames leak):
  test  = the 32 official TAD test videos (same ones the paper tested on)
  val   = 10% of the official train videos, stratified by label, fixed seed
  train = the rest

Output layout (also the layout Ultralytics classification expects):
  data/frames/<split>/<accident|normal>/<video>_f<frame>.jpg
plus data/splits.csv (one row per video) and data/frames/manifest.csv (one row per frame).

NOTE: the folder label is the VIDEO-level label. Frames from an accident video
that come before the crash are still filed under "accident".

Usage:
    python src/extract_frames.py --stride 10
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def assign_splits(index, val_frac=0.1, seed=0):
    rng = np.random.default_rng(seed)
    index = index.copy()
    index["set"] = index["split"]                      # official: train / test
    for label in ("accident", "normal"):
        vids = sorted(index[(index.split == "train") & (index.label == label)].video)
        val = rng.choice(vids, size=round(len(vids) * val_frac), replace=False)
        index.loc[index.video.isin(val), "set"] = "val"
    return index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="data/video_index.csv")
    ap.add_argument("--root", default="data/raw/extracted/TAD-benchmark")
    ap.add_argument("--out", default="data/frames")
    ap.add_argument("--stride", type=int, default=10, help="keep every Nth frame")
    ap.add_argument("--max-side", type=int, default=1280, help="shrink larger frames to this long side")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    index = assign_splits(pd.read_csv(args.index), seed=args.seed)
    index.drop(columns=["split"]).to_csv("data/splits.csv", index=False)
    out, rows = Path(args.out), []
    for v in index.itertuples():
        dst = out / v.set / v.label
        dst.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(Path(args.root) / v.path))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % args.stride == 0:
                h, w = frame.shape[:2]
                s = args.max_side / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                name = f"{v.video}_f{i:05d}.jpg"
                cv2.imwrite(str(dst / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"file": f"{v.set}/{v.label}/{name}", "video": v.video, "set": v.set,
                             "video_label": v.label, "frame": i,
                             "second": round(i / v.fps, 2) if v.fps else None})
            i += 1
        cap.release()
    man = pd.DataFrame(rows)
    man.to_csv(out / "manifest.csv", index=False)
    print(index.groupby(["set", "label"]).video.count().unstack())
    print(man.groupby(["set", "video_label"]).file.count().unstack())


if __name__ == "__main__":
    main()
