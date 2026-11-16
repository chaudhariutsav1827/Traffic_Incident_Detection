"""Method 3 (optional): multi-frame temporal verification on detector output.

Idea from Ranjan et al. 2026: a single-frame detection is not trusted on its
own. An alert is raised only when at least K of the last N frames contain an
accident detection. This removes isolated false positives at the cost of a
short alert delay.

This file holds (1) the rule itself, (2) the metrics used to judge it, and
(3) a CLI that runs a trained model over a video and reports both.

Usage:
    python src/temporal_check.py --weights runs/train/yolov8m/weights/best.pt \
        --video path/to/video.mp4 --n 5 --k 3
"""
import argparse
from collections import deque

import numpy as np


def temporal_filter(frame_hits, n=5, k=3):
    """frame_hits: per-frame booleans (detector fired). Returns per-frame alert booleans."""
    window = deque(maxlen=n)
    alerts = []
    for hit in frame_hits:
        window.append(bool(hit))
        alerts.append(sum(window) >= k)
    return np.array(alerts, dtype=bool)


def false_positive_rate(pred, truth):
    """Share of truly normal frames that were flagged."""
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    normal = ~truth
    return float((pred & normal).sum() / normal.sum()) if normal.any() else float("nan")


def recall(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    return float((pred & truth).sum() / truth.sum()) if truth.any() else float("nan")


def first_alert_delay(reference, alerts, fps):
    """Seconds from the first True frame in `reference` to the first alert at or after it.

    Pass the ground truth as `reference` to get delay after accident onset; without
    ground truth, pass the raw detector hits (delay after the detector's first hit).
    """
    ref_idx = np.flatnonzero(reference)
    if len(ref_idx) == 0:
        return None
    alert_idx = np.flatnonzero(alerts)
    alert_idx = alert_idx[alert_idx >= ref_idx[0]]
    if len(alert_idx) == 0:
        return None
    return float((alert_idx[0] - ref_idx[0]) / fps)


def compare(raw_hits, truth, fps, n=5, k=3):
    """Raw detector vs temporally verified output on one frame sequence."""
    alerts = temporal_filter(raw_hits, n, k)
    fp_raw, fp_ver = false_positive_rate(raw_hits, truth), false_positive_rate(alerts, truth)
    return {
        "fp_rate_raw": fp_raw, "fp_rate_verified": fp_ver,
        "fp_reduction_pct": 100 * (fp_raw - fp_ver) / fp_raw if fp_raw else 0.0,
        "recall_raw": recall(raw_hits, truth), "recall_verified": recall(alerts, truth),
        "alert_delay_raw_s": first_alert_delay(truth, raw_hits, fps),
        "alert_delay_verified_s": first_alert_delay(truth, alerts, fps),
    }


def main():
    import cv2
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--conf", type=float, default=0.4)   # best threshold reported by Xu et al.
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS) or 25.0
    model = YOLO(args.weights)
    hits = [len(r.boxes) > 0 for r in
            model.predict(args.video, stream=True, conf=args.conf, imgsz=args.imgsz, verbose=False)]
    alerts = temporal_filter(hits, args.n, args.k)
    print(f"frames: {len(hits)}  fps: {fps:.1f}")
    print(f"frames flagged by detector: {sum(hits)}")
    print(f"frames flagged after {args.k}-of-{args.n} check: {int(alerts.sum())}")
    print(f"alert delay: {first_alert_delay(hits, alerts, fps)} s")


if __name__ == "__main__":
    main()
