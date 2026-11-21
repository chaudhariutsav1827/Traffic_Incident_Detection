"""Phase II: turn per-frame scores (eval_videos.py) into video-level alert results.

A video "alerts" if, at some frame, at least K of the last N frames have an
accident box with confidence >= c. TAD labels are per video (accident / normal),
so the unit of evaluation is the video:

    TP  accident video with >= 1 alert      FN  accident video, no alert
    FP  normal video with >= 1 alert        TN  normal video, no alert

Also reported: false-alarm events per hour on normal videos (rising edges with
a cooldown, as live_detect.py counts them), time to first alert on accident
videos (TAD gives no accident onset time, so this is seconds from video start),
and the share of frames the reliability gate would flag.

The setting (c, N, K) is chosen on the *tune* videos (TAD train split) by
accuracy (both sets are balanced, and F1 rewards alerting on every video),
ties broken by fewer false alarms per hour, then applied unchanged to *test*.

Threshold-free check: video AUC, scoring each video by its highest
10-frame rolling mean of accident confidence (0.5 = cannot separate).

Usage:
    python src/score_videos.py --models yolov8n yolo11n
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

CONFS = np.round(np.arange(0.10, 0.851, 0.05), 2)
WINDOWS = [(1, 1), (5, 3), (10, 5), (10, 8), (25, 10), (25, 20), (50, 25), (50, 40)]
DEFAULT = (0.4, 5, 3)   # live_detect.py defaults


def alerts(hits, n, k):
    c = np.cumsum(np.concatenate([[0], hits.astype(int)]))
    win = c[1:] - c[np.maximum(np.arange(1, len(c)) - n, 0)]
    return win >= k


def events(alert, fps, cooldown):
    rising = np.flatnonzero(alert & ~np.concatenate([[False], alert[:-1]]))
    n, last = 0, -1e9
    for i in rising:
        if i / fps - last >= cooldown:
            n, last = n + 1, i / fps
    return n


def video_metrics(frames, meta, c, n, k, cooldown):
    rows = []
    for _, v in meta.iterrows():
        df = frames[v.video]
        a = alerts(df.max_conf.values >= c, n, k)
        first = np.flatnonzero(a)
        rows.append({"video": v.video, "label": v.label, "alert": bool(a.any()),
                     "first_alert_s": first[0] / v.fps if len(first) else np.nan,
                     "events": events(a, v.fps, cooldown), "seconds": len(df) / v.fps})
    return pd.DataFrame(rows)


def summarise(vm):
    acc, nor = vm[vm.label == "accident"], vm[vm.label == "normal"]
    tp, fn = int(acc.alert.sum()), int((~acc.alert).sum())
    fp, tn = int(nor.alert.sum()), int((~nor.alert).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "accuracy": (tp + tn) / len(vm),
            "false_alarms_per_hour": nor.events.sum() / (nor.seconds.sum() / 3600),
            "median_first_alert_s": float(acc.first_alert_s.median())}


def video_auc(frames, meta, n=10):
    """Mann-Whitney AUC of a per-video score: max rolling mean of max_conf."""
    score = meta.video.map(lambda v: frames[v].max_conf.rolling(n, min_periods=1).mean().max())
    pos = (meta.label == "accident").values
    r = score.rank().values
    n1, n0 = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load(frames_dir, model, set_name):
    meta = pd.read_csv(frames_dir / f"{set_name}_videos.csv")
    d = frames_dir / model / set_name
    frames = {v: pd.read_csv(d / f"{v}.csv") for v in meta.video}
    return meta, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--frames", default="results/phase2/frames")
    ap.add_argument("--out", default="results/phase2")
    ap.add_argument("--cooldown", type=float, default=10.0)
    ap.add_argument("--dark-thr", type=float, default=50.0)
    ap.add_argument("--flat-thr", type=float, default=12.0)
    args = ap.parse_args()

    fd, out = Path(args.frames), Path(args.out)
    sweep, final, per_video = [], [], []
    for model in args.models:
        tune_meta, tune_frames = load(fd, model, "tune")
        test_meta, test_frames = load(fd, model, "test")
        for c, (n, k) in itertools.product(CONFS, WINDOWS):
            s = summarise(video_metrics(tune_frames, tune_meta, c, n, k, args.cooldown))
            sweep.append({"model": model, "set": "tune", "conf": c, "n": n, "k": k, **s})
        tune = pd.DataFrame([r for r in sweep if r["model"] == model])
        best = tune.sort_values(["accuracy", "false_alarms_per_hour"],
                                ascending=[False, True]).iloc[0]
        chosen = {"default": DEFAULT, "tuned": (float(best.conf), int(best.n), int(best.k))}

        timing = pd.read_csv(fd / model / "test" / "_timing.csv")
        allf = pd.concat(test_frames.values())
        gate = ((allf.brightness < args.dark_thr) | (allf.contrast < args.flat_thr)).mean()
        for tag, (c, n, k) in chosen.items():
            for set_name, meta, frames in (("tune", tune_meta, tune_frames),
                                           ("test", test_meta, test_frames)):
                vm = video_metrics(frames, meta, c, n, k, args.cooldown)
                final.append({"model": model, "setting": tag, "set": set_name, "conf": c,
                              "n": n, "k": k, **summarise(vm),
                              "video_auc": round(video_auc(frames, meta), 3),
                              "ms_per_frame": round(timing.ms_per_frame_model.mean(), 1),
                              "gate_flagged_frames": round(float(gate), 4)})
                if set_name == "test":
                    per_video.append(vm.assign(model=model, setting=tag))

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sweep).to_csv(out / "video_sweep.csv", index=False)
    res = pd.DataFrame(final)
    res.to_csv(out / "video_results.csv", index=False)
    pd.concat(per_video).to_csv(out / "video_per_video.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
