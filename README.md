# Traffic_Incident_Detection
AI-Based Traffic Incident Detection Using Deep Learning and Computer Vision

Phase I research question: how do controlled levels of resolution loss, illumination
change and occlusion affect the detection performance and speed of YOLOv8 and YOLO11
on a public CCTV traffic-accident dataset?

## Changes from the proposal

1. **TAD has no public boxes.** The public TAD release (Xu et al. 2025) is 404 videos
   labelled accident / normal per video. The bounding boxes described in the paper are
   not included, so box detection cannot be trained on it.
2. **Frame classification on TAD failed** (kept as a negative result). YOLOv8n-cls trained
   on TAD frames reached 86-94% validation accuracy but only 47-56% on the 32 official test
   videos, i.e. chance. Predictions were almost constant within each test video: the model
   learned scenes, not accidents. Most accident videos are low-resolution internet clips
   while almost all normal videos are 1080p CCTV, a shortcut the model can exploit.
   Results: `results/first_run_all_data_results.csv`, `results/hd_v8n/results.csv`.
3. **Detection on a public CCTV dataset with boxes.** The study therefore uses the
   *CCTV Traffic Accident Object Detection* dataset (Hugging Face
   `justjuu/traffic-accident-cctv-object-detection`, CC0, originally Roboflow Universe):
   2,763 images at 640 x 640 with two box classes, `accident` and `non_accident`.
   The research question, models, degradations and levels are unchanged.

## Pipeline (detection, main study)

| Step | Script | Output |
|---|---|---|
| 1. Convert to YOLO format | `src/prepare_cctv.py` | `data/cctv_yolo/` + `data.yaml` |
| 2. Train | `src/train_det.py` | `runs/train/<model>/weights/best.pt` |
| 3. Degrade test set | `src/degrade.py --det` | `data/degraded_det/<condition>/` (clean + 9) |
| 4. Evaluate | `src/evaluate_det.py` | `results/det/results.csv` |
| 5. Plot | `src/plot_results.py` | `results/det/degradation_<metric>.png` |
| Demo | `notebooks/demo.ipynb` | Live demo for slides 6 and 8 |

TAD scripts (negative result): `inspect_archive.py`, `index_videos.py`,
`extract_frames.py`, `build_cls_dataset.py`, `train.py`, `evaluate.py`.
`temporal_check.py` holds the optional K-of-N multi-frame check (not used: the
detection dataset is still images, not video).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt pyarrow
```

Download the four parquet files from
https://huggingface.co/datasets/justjuu/traffic-accident-cctv-object-detection/tree/main/data
into `data/raw/cctv_hf/`.

## Run

```bash
python src/prepare_cctv.py
python src/train_det.py --model yolov8n.pt
python src/train_det.py --model yolo11n.pt
python src/degrade.py --det data/cctv_yolo --out data/degraded_det
python src/evaluate_det.py --weights yolov8n=runs/train/yolov8n/weights/best.pt yolo11n=runs/train/yolo11n/weights/best.pt
python src/plot_results.py --csv results/det/results.csv --metric map50
```

## Experimental setup

| | |
|---|---|
| Split | Dataset's own: 2,122 train / 316 val / 325 test images |
| Models | YOLOv8n and YOLO11n (Ultralytics), COCO-pretrained |
| Training | 50 epochs, batch 16, 640 px, seed 0, identical for both models |
| Augmentation | Ultralytics defaults (mosaic, scale, flip) but colour/brightness jitter off |
| Evaluation | Test split, conf 0.001, NMS IoU 0.7, batch 1 for latency |
| Hardware | NVIDIA GeForce GTX 1650 (4 GB), PyTorch 2.6 + CUDA 12.4 |

| Factor | Levels | How |
|---|---|---|
| Resolution | 75%, 50%, 25% | Downscale the 640 px input, resize back |
| Illumination | x0.4, x0.7, x1.4 | Multiply pixel intensities, clip to 0-255 |
| Occlusion | 10%, 20%, 30% of area | 4 random black rectangles, fixed seed per image |

Held constant: test images, trained weights, input size, thresholds, metric code, seeds.
Models are trained on clean data only; degradations are applied to the test split only.

## Known limitations

- The dataset was expanded from 1,485 unique frames to about 2,800 with flips and
  brightness changes **before** splitting, so near-duplicates may sit in different splits
  and clean scores may be optimistic. No exact duplicates were found across splits.
- Brightness changes of +/-20% are already baked into the images.
- Some images are dashcam footage, not fixed CCTV.
- Nano models only, one seed.

Published numbers used for comparison are in `results/published.csv`.
