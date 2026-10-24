"""Build an index of every TAD video: official split, label, size, length.

Usage:
    python src/index_videos.py --root data/raw/extracted/TAD-benchmark --out data/video_index.csv
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/extracted/TAD-benchmark")
    ap.add_argument("--out", default="data/video_index.csv")
    args = ap.parse_args()

    root = Path(args.root)
    rows = []
    for p in sorted(root.rglob("*.mp4")):
        rel = p.relative_to(root)
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        rows.append({
            "video": p.stem,
            "split": rel.parts[0],                                   # official train / test
            "label": "accident" if rel.parts[1].startswith("accident") else "normal",
            "path": rel.as_posix(),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": round(fps, 2), "frames": n,
            "seconds": round(n / fps, 1) if fps else None,
            "mb": round(p.stat().st_size / 1e6, 2),
        })
        cap.release()
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby(["split", "label"]).agg(
        videos=("video", "count"), frames=("frames", "sum"),
        median_s=("seconds", "median"), hours=("seconds", lambda s: round(s.sum() / 3600, 2))))
    print("duplicate video names:", int(df.video.duplicated().sum()))
    print("saved", args.out)


if __name__ == "__main__":
    main()
