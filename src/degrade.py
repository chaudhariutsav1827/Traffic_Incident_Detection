"""Build degraded copies of the held-out test set (one degradation at a time).

Every condition, including "clean", goes through the same base step: the image
is resized so its long side equals the model input size (640). Degradations are
applied *after* that, so a "50% resolution" level really halves the detail the
detector sees instead of being hidden by the detector's own downscaling.

The class sub-folders (accident / normal) are mirrored unchanged:
    data/tad_cls/test/<class>/x.jpg  ->  data/degraded/<condition>/<class>/x.jpg

For a detection dataset, pass --det: box labels are normalised and none of the
degradations move objects, so the label files are copied unchanged and a
data.yaml is written for each condition.

Usage:
    python src/degrade.py --det data/cctv_yolo --out data/degraded_det
    python src/degrade.py --src data/tad_cls/test --out data/degraded
"""
import argparse
import shutil
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# condition name -> (kind, level)
CONDITIONS = {
    "clean": ("clean", None),
    "res_75": ("resolution", 0.75),
    "res_50": ("resolution", 0.50),
    "res_25": ("resolution", 0.25),
    "illum_0.4": ("illumination", 0.4),
    "illum_0.7": ("illumination", 0.7),
    "illum_1.4": ("illumination", 1.4),
    "occ_10": ("occlusion", 0.10),
    "occ_20": ("occlusion", 0.20),
    "occ_30": ("occlusion", 0.30),
}


def base_resize(img, size=640):
    """Resize so the long side equals `size` (same as the detector's letterbox scale)."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    if s == 1:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


def reduce_resolution(img, scale):
    """Downscale by `scale`, then upscale back to the original size."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def change_illumination(img, factor):
    """Multiply pixel intensities by `factor` and clip to [0, 255]."""
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def occlude(img, fraction, rng, n_rects=4):
    """Cover about `fraction` of the image area with `n_rects` black rectangles.

    Rectangles are placed without overlap where possible, so the covered area
    matches the requested level. Positions are random and unrelated to objects.
    """
    h, w = img.shape[:2]
    out = img.copy()
    mask = np.zeros((h, w), dtype=bool)
    area_each = fraction * h * w / n_rects
    for _ in range(n_rects):
        for attempt in range(200):
            aspect = rng.uniform(0.5, 2.0)  # width / height
            rw = int(min(w, round(np.sqrt(area_each * aspect))))
            rh = int(min(h, round(area_each / max(rw, 1))))
            x = int(rng.integers(0, w - rw + 1))
            y = int(rng.integers(0, h - rh + 1))
            if not mask[y:y + rh, x:x + rw].any() or attempt == 199:
                break
        mask[y:y + rh, x:x + rw] = True
        out[y:y + rh, x:x + rw] = 0
    return out, float(mask.mean())


def apply(img, kind, level, rng):
    if kind == "clean":
        return img, None
    if kind == "resolution":
        return reduce_resolution(img, level), None
    if kind == "illumination":
        return change_illumination(img, level), None
    if kind == "occlusion":
        return occlude(img, level, rng)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/tad_cls/test", help="clean test folder (class sub-folders)")
    ap.add_argument("--det", help="YOLO detection dataset root (uses its images/test + labels/test)")
    ap.add_argument("--out", default="data/degraded")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", help="subset of condition names")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    src = Path(args.det) / "images" / "test" if args.det else Path(args.src)
    sub = Path("images/test") if args.det else Path()     # where images go inside a condition
    images = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"no images under {src}")

    for cond in args.only or CONDITIONS:
        kind, level = CONDITIONS[cond]
        covered = []
        for p in images:
            img = cv2.imread(str(p))
            if img is None:
                print("unreadable, skipped:", p)
                continue
            # per-image seed: same image always gets the same rectangles
            rng = np.random.default_rng([args.seed, zlib.crc32(p.name.encode())])
            deg, cov = apply(base_resize(img, args.imgsz), kind, level, rng)
            if cov is not None:
                covered.append(cov)
            dst = (out / cond / sub / p.relative_to(src)).with_suffix(".jpg")
            dst.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dst), deg, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if args.det:
            shutil.copytree(Path(args.det) / "labels" / "test", out / cond / "labels" / "test",
                            dirs_exist_ok=True)
            names = yaml.safe_load((Path(args.det) / "data.yaml").read_text())["names"]
            cfg = {"path": str(out / cond), "train": "images/test", "val": "images/test",
                   "test": "images/test", "names": names}
            (out / cond / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        extra = f", mean covered area {np.mean(covered):.3f}" if covered else ""
        print(f"{cond}: {len(images)} images{extra}")


if __name__ == "__main__":
    main()
