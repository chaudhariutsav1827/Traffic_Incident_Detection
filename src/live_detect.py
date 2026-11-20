"""Phase II: live accident detection on a video file, webcam or RTSP stream.

Per frame:
    YOLO detector -> accident boxes (class 0) above --conf
    -> stationary check: keep boxes still in place ~1 s later (crashed vehicles stop)
    -> K-of-N temporal check (same rule as temporal_check.py) -> alert
    -> reliability gate: dark, near-uniform (blocked) or blurred frames are marked
       "camera unreliable" instead of being read as "no accident".

Outputs in --out (default runs/live/<source name>/):
    annotated.mp4   video with boxes and a status banner (unless --no-video)
    frames.csv      per processed frame: time, hit, max conf, alert, brightness, reliable
    alerts.csv      one row per alert event (rising edge, with cooldown) + snapshot path
    snapshots/      frame image saved at each alert
    summary.json    totals, first alert time, processing speed

Usage:
    python src/live_detect.py --weights runs/train/yolov8n/weights/best.pt \
        --source data/raw/extracted/TAD-benchmark/test/accident/videox_test_T1.mp4
    python src/live_detect.py --weights ... --source 0 --show          # webcam
    python src/live_detect.py --weights ... --source rtsp://host/stream --show
"""
import argparse
import csv
import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ACCIDENT_CLASS = 0  # data.yaml: 0 = accident, 1 = non_accident

GREEN, RED, ORANGE, WHITE = (0, 170, 0), (0, 0, 230), (0, 140, 255), (255, 255, 255)


def parse_source(src):
    src = src.strip().strip('"').strip("'")
    return int(src) if src.isdigit() else src


def frame_reliability(frame, dark_thr=50.0, flat_thr=12.0, blur_thr=50.0):
    """Cheap checks on the raw frame. Returns (brightness, contrast, reason or None).

    Thresholds (Phase II calibration): Phase I showed x0.4 brightness already costs
    ~15% mAP@50; that maps to mean gray ~45 on TAD daytime frames, while real TAD
    frames never go below 66. Sharpness = variance of the Laplacian on a 640 px
    copy; real TAD frames are >= 378, a heavily blurred / covered lens <= 11.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness, contrast = float(gray.mean()), float(gray.std())
    if brightness < dark_thr:
        return brightness, contrast, "low light"
    if contrast < flat_thr:
        return brightness, contrast, "view blocked"
    small = cv2.resize(gray, (640, round(640 * gray.shape[0] / gray.shape[1])))
    if cv2.Laplacian(small, cv2.CV_64F).var() < blur_thr:
        return brightness, contrast, "blurred / covered lens"
    return brightness, contrast, None


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


class StationaryFilter:
    """Keep only accident boxes that were already in the same place `lag` frames ago.

    Phase II finding: false alarms land on *moving* vehicles (e.g. TAD T1, live
    DOT streams), while a crashed vehicle stays put. A box counts only if a box
    with IoU >= `min_iou` existed `lag` processed frames earlier. lag = 0 disables.
    """

    def __init__(self, lag, min_iou=0.5):
        self.lag, self.min_iou = lag, min_iou
        self.hist = deque(maxlen=lag + 1)

    def __call__(self, boxes):
        if self.lag <= 0:
            return boxes, []
        self.hist.append([b for b, _ in boxes])
        if len(self.hist) <= self.lag:
            return [], boxes
        old = self.hist[0]
        keep = [(b, c) for b, c in boxes if any(iou(b, o) >= self.min_iou for o in old)]
        moving = [(b, c) for b, c in boxes if (b, c) not in keep]
        return keep, moving


def draw(frame, boxes, status, color, info, moving=()):
    # small streams (e.g. 352x240 DOT cameras) are upscaled so the overlay stays readable
    if frame.shape[1] < 960:
        f = 960 / frame.shape[1]
        frame = cv2.resize(frame, (960, round(frame.shape[0] * f)))
        sc = lambda bs: [(tuple(round(v * f) for v in b), c) for b, c in bs]  # noqa: E731
        boxes, moving = sc(boxes), sc(moving)
    for (x1, y1, x2, y2), c in moving:   # detected but ignored: not stationary
        cv2.rectangle(frame, (x1, y1), (x2, y2), (160, 160, 160), 1)
    for (x1, y1, x2, y2), c in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), RED, 3)
        cv2.putText(frame, f"accident {c:.2f}", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, RED, 2)
    h, w = frame.shape[:2]
    bar = max(40, h // 18)
    cv2.rectangle(frame, (0, 0), (w, bar), color, -1)
    scale = bar / 45
    cv2.putText(frame, status, (12, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 2)
    (tw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, 2)
    cv2.putText(frame, info, (w - tw - 12, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.7, WHITE, 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--source", required=True, help="video path, webcam index, or RTSP/HTTP URL")
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=5, help="temporal window (processed frames)")
    ap.add_argument("--k", type=int, default=3, help="hits needed inside the window")
    ap.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    ap.add_argument("--stationary-s", type=float, default=1.0,
                    help="box must stay in place this many seconds to count (0 = off)")
    ap.add_argument("--cooldown", type=float, default=10.0, help="seconds between alert events")
    ap.add_argument("--dark-thr", type=float, default=50.0, help="mean gray below = low light")
    ap.add_argument("--flat-thr", type=float, default=12.0, help="gray std below = view blocked")
    ap.add_argument("--blur-thr", type=float, default=50.0, help="sharpness below = blurred")
    ap.add_argument("--max-seconds", type=float, default=None, help="stop after this much video")
    ap.add_argument("--show", action="store_true", help="display a live window (q to quit)")
    ap.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")
    args = ap.parse_args()

    source = parse_source(args.source)
    name = f"cam{source}" if isinstance(source, int) else Path(str(source)).stem or "stream"
    out = Path(args.out or f"runs/live/{name}")
    (out / "snapshots").mkdir(parents=True, exist_ok=True)

    cap = (cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) and "://" in source
           else cv2.VideoCapture(source))
    if not cap.isOpened():
        raise SystemExit(f"cannot open source: {args.source}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    is_file = isinstance(source, str) and Path(source).exists()

    model = YOLO(args.weights)
    window = deque(maxlen=args.n)
    still = StationaryFilter(round(args.stationary_s * src_fps / args.stride))
    writer = None
    frames_rows, alerts = [], []
    last_alert_t = -1e9
    in_alert = False
    idx = processed = 0
    t_start = time.perf_counter()
    infer_ms = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % args.stride:
            continue
        # video time for files, wall time since start for live streams
        t_video = (idx - 1) / src_fps if is_file else time.perf_counter() - t_start
        if args.max_seconds and t_video > args.max_seconds:
            break

        brightness, contrast, unreliable = frame_reliability(frame, args.dark_thr, args.flat_thr, args.blur_thr)

        t0 = time.perf_counter()
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, classes=[ACCIDENT_CLASS],
                          verbose=False)[0]
        infer_ms.append((time.perf_counter() - t0) * 1000)
        boxes = [(tuple(map(int, b)), float(c))
                 for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        boxes, moving = still(boxes)
        hit = len(boxes) > 0
        max_conf = max((c for _, c in boxes), default=0.0)

        window.append(hit)
        alert_now = sum(window) >= args.k

        # one event per rising edge, and no new event inside the cooldown
        if alert_now and not in_alert and t_video - last_alert_t >= args.cooldown:
            snap = out / "snapshots" / f"alert_{len(alerts) + 1:03d}_f{idx}.jpg"
            alerts.append({
                "event": len(alerts) + 1, "frame": idx, "t_s": round(t_video, 2),
                "wall_time": datetime.now().isoformat(timespec="seconds"),
                "max_conf": round(max_conf, 3), "boxes": len(boxes),
                "camera_reliable": unreliable is None, "snapshot": snap.as_posix(),
            })
            last_alert_t = t_video
            print(f"[ALERT {len(alerts)}] t={t_video:6.1f}s frame={idx} conf={max_conf:.2f}")
            snap_pending = snap
        else:
            snap_pending = None
        in_alert = alert_now

        frames_rows.append({
            "frame": idx, "t_s": round(t_video, 3), "hit": int(hit),
            "max_conf": round(max_conf, 3), "alert": int(alert_now),
            "brightness": round(brightness, 1), "contrast": round(contrast, 1),
            "reliable": int(unreliable is None),
        })

        if alert_now:
            status, color = "ACCIDENT ALERT", RED
        elif unreliable:
            status, color = f"CAMERA UNRELIABLE ({unreliable})", ORANGE
        else:
            status, color = "MONITORING", GREEN
        fps_now = 1000 / np.mean(infer_ms[-30:])
        info = f"t={t_video:5.1f}s  hits {sum(window)}/{args.n}  {fps_now:4.0f} FPS"
        vis = draw(frame, boxes, status, color, info, moving)

        if snap_pending:
            cv2.imwrite(str(snap_pending), vis)
        if not args.no_video:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"),
                                         src_fps / args.stride, (w, h))
            writer.write(vis)
        if args.show:
            cv2.imshow("live accident detection", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        processed += 1

    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    with open(out / "frames.csv", "w", newline="") as f:
        if frames_rows:
            w = csv.DictWriter(f, fieldnames=frames_rows[0].keys())
            w.writeheader()
            w.writerows(frames_rows)
    with open(out / "alerts.csv", "w", newline="") as f:
        fields = ["event", "frame", "t_s", "wall_time", "max_conf", "boxes",
                  "camera_reliable", "snapshot"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(alerts)

    elapsed = time.perf_counter() - t_start
    summary = {
        "source": str(args.source), "weights": args.weights,
        "conf": args.conf, "n": args.n, "k": args.k, "stride": args.stride,
        "stationary_s": args.stationary_s,
        "frames_read": idx, "frames_processed": processed,
        "frames_hit": sum(r["hit"] for r in frames_rows),
        "frames_alert": sum(r["alert"] for r in frames_rows),
        "frames_unreliable": sum(1 - r["reliable"] for r in frames_rows),
        "alert_events": len(alerts),
        "first_alert_s": alerts[0]["t_s"] if alerts else None,
        "ms_inference_mean": round(float(np.mean(infer_ms)), 2) if infer_ms else None,
        "fps_end_to_end": round(processed / elapsed, 1) if elapsed else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    main()
