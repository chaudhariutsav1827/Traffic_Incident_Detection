"""Phase II demo: live accident detection dashboard.

    .venv\\Scripts\\streamlit run app/dashboard.py

Pick a detector and a source (TAD test video, uploaded file, webcam or RTSP
URL), set the confidence threshold and the K-of-N rule, and press Start. The
video plays with boxes and a status banner; alerts appear in the log on the
right with a snapshot. Pressing Stop (or changing any setting) ends the run.
"""
import sys
import tempfile
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_detect import (ACCIDENT_CLASS, GREEN, ORANGE, RED, StationaryFilter,  # noqa: E402
                         draw, frame_reliability)

st.set_page_config(page_title="Accident Detection", layout="wide")


@st.cache_resource
def load_model(path):
    return YOLO(path)


def detector_weights():
    ws = sorted((ROOT / "runs" / "train").glob("*/weights/best.pt"))
    return {w.parts[-3]: w for w in ws if "-cls" not in w.parts[-3]}


def tad_test_videos():
    root = ROOT / "data" / "raw" / "extracted" / "TAD-benchmark" / "test"
    return {f"{p.parent.name}/{p.stem}": p for p in sorted(root.glob("*/*.mp4"))}


st.title("Live traffic accident detection")
st.caption("YOLO detector per frame → K-of-N temporal check → alert. "
           "Dark or blocked views are flagged as unreliable instead of 'no accident'.")

with st.sidebar:
    st.header("Detector")
    weights = detector_weights()
    if not weights:
        st.error("No trained detector in runs/train/*/weights/best.pt")
        st.stop()
    names = list(weights)
    default = names.index("yolov8n") if "yolov8n" in names else 0
    model_name = st.selectbox("Model", names, index=default)
    st.caption("Defaults: conf 0.40, 3 of 5 frames, box still for 1 s. On test footage this cut "
               "false alarms ~75% and kept every detected accident. Stricter (conf 0.75, "
               "40 of 50) = fewer alarms but misses more accidents.")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
    n = st.slider("Window N (frames)", 1, 50, 5)
    k = st.slider("Hits needed K", 1, n, min(3, n))
    stationary_s = st.slider("Box must stay still for (s), 0 = off", 0.0, 3.0, 1.0, 0.5,
                             help="Crashed vehicles stop; boxes on moving vehicles are ignored "
                                  "(shown in thin grey).")
    stride = st.slider("Process every Nth frame", 1, 5, 1)

    st.header("Source")
    kind = st.radio("Type", ["TAD test video", "Upload", "Webcam / RTSP"])
    source = None
    if kind == "TAD test video":
        vids = tad_test_videos()
        if vids:
            source = str(vids[st.selectbox("Video", list(vids))])
        else:
            st.warning("Extract the TAD test split to data/raw/extracted/ first.")
    elif kind == "Upload":
        up = st.file_uploader("Video file", type=["mp4", "avi", "mov", "mkv"])
        if up:
            tmp = Path(tempfile.gettempdir()) / f"upload_{up.name}"
            tmp.write_bytes(up.getbuffer())
            source = str(tmp)
    else:
        s = st.text_input("Webcam index or stream URL", "0").strip().strip('"').strip("'")
        source = int(s) if s.isdigit() else s

    c1, c2 = st.columns(2)
    start = c1.button("Start", type="primary", disabled=source is None)
    c2.button("Stop")

left, right = st.columns([3, 1])
frame_box = left.empty()
stats_box = left.empty()
right.subheader("Alerts")
alert_box = right.empty()
snap_box = right.container()

if not start:
    frame_box.info("Choose a model and source, then press Start.")
    st.stop()

model = load_model(str(weights[model_name]))
with st.spinner("Connecting to source..."):
    cap = (cv2.VideoCapture(source, cv2.CAP_FFMPEG) if isinstance(source, str) and "://" in source
           else cv2.VideoCapture(source))
if not cap.isOpened():
    st.error(f"Cannot open {source!r}. Check the link (no spaces), your internet connection, "
             "and that the stream is online.")
    st.stop()
fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
is_file = isinstance(source, str) and Path(source).exists()

window = deque(maxlen=n)
still = StationaryFilter(round(stationary_s * fps_src / stride))
alerts, in_alert, last_alert_t, idx = [], False, -1e9, 0
t_start, tick = time.perf_counter(), deque(maxlen=30)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    idx += 1
    if (idx - 1) % stride:
        continue
    t_video = (idx - 1) / fps_src if is_file else time.perf_counter() - t_start
    t0 = time.perf_counter()

    _, _, unreliable = frame_reliability(frame)
    r = model.predict(frame, conf=conf, imgsz=640, classes=[ACCIDENT_CLASS], verbose=False)[0]
    boxes = [(tuple(map(int, b)), float(c))
             for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    boxes, moving = still(boxes)
    window.append(bool(boxes))
    alert_now = sum(window) >= k

    if alert_now:
        status, color = "ACCIDENT ALERT", RED
    elif unreliable:
        status, color = f"CAMERA UNRELIABLE ({unreliable})", ORANGE
    else:
        status, color = "MONITORING", GREEN
    tick.append(time.perf_counter() - t0)
    fps_now = len(tick) / sum(tick)
    vis = draw(frame, boxes, status, color,
               f"t={t_video:5.1f}s  hits {sum(window)}/{n}  {fps_now:4.0f} FPS", moving)
    rgb = cv2.cvtColor(cv2.resize(vis, (960, int(960 * vis.shape[0] / vis.shape[1]))),
                       cv2.COLOR_BGR2RGB)
    frame_box.image(rgb, channels="RGB")

    if alert_now and not in_alert and t_video - last_alert_t >= 10.0:
        last_alert_t = t_video
        alerts.append({"#": len(alerts) + 1, "video time (s)": round(t_video, 1),
                       "clock": datetime.now().strftime("%H:%M:%S"),
                       "conf": round(max(c for _, c in boxes), 2),
                       "camera ok": unreliable is None})
        snap_box.image(rgb, caption=f"Alert {len(alerts)} at {t_video:.1f}s")
        alert_box.dataframe(pd.DataFrame(alerts), hide_index=True)
    in_alert = alert_now
    stats_box.markdown(f"**Frame** {idx} · **Model** {model_name} · "
                       f"**Rule** {k}-of-{n} at conf ≥ {conf:.2f}, still ≥ {stationary_s:.1f}s · "
                       f"**Alerts** {len(alerts)}")

cap.release()
if not alerts:
    alert_box.write("No alerts.")
st.success(f"Finished: {idx} frames, {len(alerts)} alert(s).")
