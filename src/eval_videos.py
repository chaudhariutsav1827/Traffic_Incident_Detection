"""Phase II: score every frame of a set of TAD videos with one or more detectors.

Saves one CSV per (model, video) with the highest "accident" confidence in each
frame (boxes at or above --conf), plus frame brightness and contrast for the
reliability gate. Thresholds and the K-of-N rule are applied afterwards by
score_videos.py, so one pass here supports any threshold sweep.

Resumable: videos whose CSV already exists are skipped.

Video sets:
    test  the 32 official TAD test videos (16 accident, 16 normal)
    tune  --tune-per-class accident + normal videos drawn (seed 0) from the official
          TAD train split; used only to pick the threshold and K-of-N setting

Usage:
    python src/eval_videos.py --set tune test \
        --weights yolov8n=runs/train/yolov8n/weights/best.pt yolo11n=runs/train/yolo11n/weights/best.pt
"""
import argparse
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

ACCIDENT_CLASS = 0


def video_set(index, name, per_class, seed):
    df = pd.read_csv(index)
    if name == "test":
        return df[df.split == "test"]
    if name == "tune":
        tr = df[df.split == "train"]
        return pd.concat([g.sample(per_class, random_state=seed) for _, g in tr.groupby("label")])
    raise ValueError(name)


def ensure_extracted(rel_paths, root, zip_path):
    missing = [p for p in rel_paths if not (root / p).exists()]
    if not missing:
        return
    with zipfile.ZipFile(zip_path) as z:
        for p in missing:
            z.extract(f"{root.name}/{p}", root.parent)
    print(f"extracted {len(missing)} videos")


def score_video(model, path, args):
    rows, speed = [], []
    for i, r in enumerate(model.predict(str(path), stream=True, conf=args.conf, imgsz=args.imgsz,
                                        classes=[ACCIDENT_CLASS], device=args.device,
                                        verbose=False)):
        gray = cv2.cvtColor(r.orig_img, cv2.COLOR_BGR2GRAY)
        confs = r.boxes.conf.tolist()
        rows.append({"frame": i + 1, "max_conf": round(max(confs, default=0.0), 4),
                     "n_boxes": len(confs), "brightness": round(float(gray.mean()), 1),
                     "contrast": round(float(gray.std()), 1)})
        speed.append(sum(r.speed.values()))
    return pd.DataFrame(rows), float(np.mean(speed)) if speed else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True, help="name=path/to/best.pt ...")
    ap.add_argument("--set", nargs="+", default=["test"], choices=["test", "tune"])
    ap.add_argument("--index", default="data/video_index.csv")
    ap.add_argument("--root", default="data/raw/extracted/TAD-benchmark")
    ap.add_argument("--zip", default="data/raw/TAD-benchmark.zip")
    ap.add_argument("--out", default="results/phase2/frames")
    ap.add_argument("--tune-per-class", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.05, help="lowest threshold kept")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    for set_name in args.set:
        vids = video_set(args.index, set_name, args.tune_per_class, args.seed)
        ensure_extracted(vids.path.tolist(), root, args.zip)
        (out / f"{set_name}_videos.csv").parent.mkdir(parents=True, exist_ok=True)
        vids.to_csv(out / f"{set_name}_videos.csv", index=False)
        for spec in args.weights:
            name, w = spec.split("=", 1)
            model = YOLO(w)
            d = out / name / set_name
            d.mkdir(parents=True, exist_ok=True)
            timing_file = d / "_timing.csv"
            timing = pd.read_csv(timing_file) if timing_file.exists() else pd.DataFrame()
            for _, v in vids.iterrows():
                dst = d / f"{v.video}.csv"
                if dst.exists():
                    continue
                t0 = time.perf_counter()
                df, ms = score_video(model, root / v.path, args)
                tmp = dst.with_suffix(".tmp")
                df.to_csv(tmp, index=False)
                tmp.replace(dst)
                wall = time.perf_counter() - t0
                timing = pd.concat([timing, pd.DataFrame([{
                    "video": v.video, "frames": len(df), "ms_per_frame_model": round(ms, 2),
                    "fps_wall": round(len(df) / wall, 1)}])], ignore_index=True)
                timing.to_csv(timing_file, index=False)
                print(f"{name} {set_name} {v.video}: {len(df)} frames, "
                      f"{len(df) / wall:.1f} FPS, hit frames@0.4={int((df.max_conf >= 0.4).sum())}")


if __name__ == "__main__":
    main()
