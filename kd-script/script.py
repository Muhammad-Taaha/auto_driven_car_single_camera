#!/usr/bin/env python3
"""Pseudo-label pipeline for fine-tuning YOLO26 depth on robot-view video.

Steps (run in this order):
  extract      videos -> sampled frames  (robot_data/images/{train,val})
  check-scale  optional: estimate a scale factor from a few tape-measured photos
  label        big teacher model -> float32 .npy depth maps in meters (robot_data/depth/...)
  train        fine-tune the small student model on the pseudo-labels
  eval         compare models against the pseudo-labels in a distance range
  export       export the chosen weights to LiteRT (.tflite) for the Android app

Install:  pip install ultralytics opencv-python numpy
Note: the pseudo-labels come from the teacher, so "eval" measures agreement with the
teacher, not accuracy against real distances. Use check-scale / tape measurements for that.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}


# --------------------------------------------------------------------------- helpers
def to_numpy(depth_result):
    return depth_result.depth.data.cpu().numpy().astype(np.float32)


def resize_like(arr, shape, interp=cv2.INTER_LINEAR):
    if arr.shape == tuple(shape):
        return arr
    return cv2.resize(arr, (shape[1], shape[0]), interpolation=interp)


def predict_depth(model, img, imgsz, tta=False):
    """Return (depth_m, logdiff). logdiff is a flip-disagreement map (None without tta)."""
    d1 = to_numpy(model(img, imgsz=imgsz, verbose=False)[0])
    if not tta:
        return d1, None
    flipped = cv2.flip(img, 1)
    d2 = to_numpy(model(flipped, imgsz=imgsz, verbose=False)[0])[:, ::-1]
    d1 = np.clip(d1, 1e-3, None)
    d2 = np.clip(np.ascontiguousarray(d2), 1e-3, None)
    l1, l2 = np.log(d1), np.log(d2)
    return np.exp((l1 + l2) / 2.0), np.abs(l1 - l2)


# --------------------------------------------------------------------------- extract
def cmd_extract(a):
    root = Path(a.root)
    vids = sorted(p for p in Path(a.videos).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        sys.exit(f"No videos found in {a.videos}")
    val = set(a.val_videos or [])
    if not val and len(vids) > 1:
        val = {vids[-1].stem}
        print(f"No --val-videos given; using '{vids[-1].stem}' as the validation video.")
    if len(vids) == 1:
        print("Warning: only one video. Train and val will share a room, which inflates results.")

    for v in vids:
        split = "val" if v.stem in val else "train"
        out = root / "images" / split
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps / a.fps)))
        i = kept = 0
        last = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                h, w = frame.shape[:2]
                if w > a.width:
                    frame = cv2.resize(frame, (a.width, int(round(h * a.width / w))),
                                       interpolation=cv2.INTER_AREA)
                small = cv2.cvtColor(cv2.resize(frame, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                # skip near-duplicate frames (robot stopped or turning slowly)
                if last is None or float(np.abs(small - last).mean()) > a.min_diff:
                    cv2.imwrite(str(out / f"{v.stem}_{kept:05d}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    last = small
                    kept += 1
            i += 1
        cap.release()
        print(f"{v.name}: kept {kept} frames -> {split}")
    print("Check a few saved frames to make sure they are upright and not blurry.")


# --------------------------------------------------------------------------- label
def cmd_label(a):
    from ultralytics import YOLO

    model = YOLO(a.teacher)
    root = Path(a.root)
    for split in ("train", "val"):
        imgdir = root / "images" / split
        if not imgdir.exists():
            continue
        outdir = root / "depth" / split
        prevdir = root / "preview" / split
        outdir.mkdir(parents=True, exist_ok=True)
        files = sorted(imgdir.glob("*.jpg"))
        valid_fracs = []
        for n, p in enumerate(files):
            target = outdir / f"{p.stem}.npy"
            if target.exists() and not a.overwrite:
                continue
            img = cv2.imread(str(p))
            d, ld = predict_depth(model, img, a.imgsz, a.tta)
            d = resize_like(d, img.shape[:2]) * a.scale
            bad = ~np.isfinite(d) | (d < a.min_depth) | (d > a.max_depth)
            if ld is not None:
                ld = resize_like(ld, img.shape[:2])
                bad |= ld > a.consistency  # drop pixels where the flip prediction disagrees
            d[bad] = 0.0  # 0 = invalid, ignored in training
            np.save(target, d.astype(np.float32))
            valid_fracs.append(float((~bad).mean()))
            if a.preview and n % a.preview == 0:
                prevdir.mkdir(parents=True, exist_ok=True)
                norm = np.clip(d / a.max_depth, 0, 1)
                color = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
                color[d <= 0] = 0
                cv2.imwrite(str(prevdir / f"{p.stem}.jpg"), np.hstack([img, color]))
            if (n + 1) % 50 == 0:
                print(f"[{split}] {n + 1}/{len(files)}")
        if valid_fracs:
            print(f"[{split}] labeled {len(valid_fracs)} images, "
                  f"mean valid pixels {100 * np.mean(valid_fracs):.0f}%")
    print(f"Open {root / 'preview'} and look at the side-by-side previews before training.")


# --------------------------------------------------------------------------- check-scale
def cmd_check_scale(a):
    from ultralytics import YOLO

    model = YOLO(a.teacher)
    ratios = []
    with open(a.csv, newline="") as f:
        for row in csv.DictReader(f):  # columns: image, meters
            img = cv2.imread(str(Path(a.images) / row["image"]))
            if img is None:
                print(f"skip {row['image']} (not found)")
                continue
            d, _ = predict_depth(model, img, a.imgsz, False)
            d = resize_like(d, img.shape[:2])
            h, w = d.shape
            r = a.patch
            pred = float(np.median(d[h // 2 - r:h // 2 + r, w // 2 - r:w // 2 + r]))
            true = float(row["meters"])
            ratios.append(true / pred)
            print(f"{row['image']}: true {true:.2f} m, predicted {pred:.2f} m, ratio {true / pred:.3f}")
    if not ratios:
        sys.exit("No usable rows.")
    print(f"\nSuggested --scale for the label step: {np.median(ratios):.3f}  "
          f"(spread {min(ratios):.3f} to {max(ratios):.3f})")
    print("Put the box face in the image center, and measure along the camera axis.")


# --------------------------------------------------------------------------- train
def write_yaml(a):
    root = Path(a.root).resolve()
    if "images" in root.parts:
        sys.exit("Do not put the dataset under a folder named 'images' (path swapping breaks).")
    train = ["images/train"] + [str(Path(p).resolve()) for p in (a.extra_train or [])]
    lines = [
        f"path: {root.as_posix()}",
        "train: [" + ", ".join(Path(t).as_posix() if not t.startswith("images") else t for t in train) + "]",
        "val: images/val",
        "nc: 1",
        "names:",
        "  0: depth",
        f"max_depth: {a.max_depth}",
    ]
    yp = root / "robot_depth.yaml"
    yp.write_text("\n".join(lines) + "\n")
    return yp


def cmd_train(a):
    from ultralytics import YOLO

    yp = write_yaml(a)
    print(f"Dataset YAML: {yp}")
    model = YOLO(a.student)
    model.train(
        data=str(yp),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        optimizer="AdamW",
        lr0=1e-4,
        warmup_bias_lr=1e-4,
        name=a.name,
    )
    best = getattr(getattr(model, "trainer", None), "best", None)
    print(f"Best weights: {best}")
    print("The trainer calibrates scale on the val split, which is made of teacher labels, "
          "so the student inherits the teacher's scale. Fix the scale in the label step first.")


# --------------------------------------------------------------------------- eval
def depth_metrics(pred, gt, lo, hi):
    m = np.isfinite(pred) & (pred > 0) & (gt > lo) & (gt < hi)
    if m.sum() < 100:
        return None
    p, g = pred[m], gt[m]
    ratio = np.maximum(p / g, g / p)
    return (float(np.mean(np.abs(p - g) / g)),
            float(math.sqrt(np.mean((p - g) ** 2))),
            float(np.mean(ratio < 1.25)))


def cmd_eval(a):
    from ultralytics import YOLO

    root = Path(a.root)
    files = sorted((root / "images" / "val").glob("*.jpg"))
    if not files:
        sys.exit("No val images found.")
    results = {}
    for w in a.models:
        model = YOLO(w)
        rows = []
        for p in files:
            gt_path = root / "depth" / "val" / f"{p.stem}.npy"
            if not gt_path.exists():
                continue
            img = cv2.imread(str(p))
            gt = np.load(gt_path)
            pred = resize_like(to_numpy(model(img, imgsz=a.imgsz, verbose=False)[0]), gt.shape)
            r = depth_metrics(pred, gt, a.min_range, a.max_range)
            if r:
                rows.append(r)
        if not rows:
            print(f"{w}: no valid images")
            continue
        arr = np.array(rows).mean(axis=0)
        results[str(w)] = {"abs_rel": arr[0], "rmse_m": arr[1], "delta1": arr[2], "images": len(rows)}
        print(f"{w}\n  AbsRel {arr[0]:.3f}  RMSE {arr[1]:.3f} m  delta1 {arr[2]:.3f}  ({len(rows)} images, "
              f"{a.min_range}-{a.max_range} m, imgsz {a.imgsz})")
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=2))
        print(f"Saved {a.out}")


# --------------------------------------------------------------------------- export
def cmd_export(a):
    from ultralytics import YOLO

    path = YOLO(a.weights).export(format="litert", imgsz=a.imgsz)
    print(f"Exported: {path}")
    print("Compare the exported model's output with the .pt model on a few images before using it.")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="sample frames from videos")
    p.add_argument("--videos", required=True, help="folder with one video per room")
    p.add_argument("--root", default="robot_data")
    p.add_argument("--fps", type=float, default=2.0, help="sampling rate")
    p.add_argument("--width", type=int, default=640, help="max frame width")
    p.add_argument("--min-diff", type=float, default=4.0, help="skip frames more similar than this")
    p.add_argument("--val-videos", nargs="*", help="video names (no extension) held out for validation")
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser("label", help="generate pseudo-label depth maps with the teacher")
    p.add_argument("--root", default="robot_data")
    p.add_argument("--teacher", default="yolo26l-depth.pt", help="use yolo26x-depth.pt for the best labels")
    p.add_argument("--imgsz", type=int, default=768, help="teacher was trained at 768")
    p.add_argument("--scale", type=float, default=1.0, help="multiply depth (from check-scale)")
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=True, help="flip averaging")
    p.add_argument("--consistency", type=float, default=0.15, help="max flip log-disagreement kept")
    p.add_argument("--min-depth", type=float, default=0.2)
    p.add_argument("--max-depth", type=float, default=10.0)
    p.add_argument("--preview", type=int, default=20, help="save a preview every N images (0 = off)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_label)

    p = sub.add_parser("check-scale", help="estimate teacher scale from tape-measured photos")
    p.add_argument("--images", required=True)
    p.add_argument("--csv", required=True, help="CSV with columns: image,meters")
    p.add_argument("--teacher", default="yolo26l-depth.pt")
    p.add_argument("--imgsz", type=int, default=768)
    p.add_argument("--patch", type=int, default=20, help="half-size of center patch in pixels")
    p.set_defaults(fn=cmd_check_scale)

    p = sub.add_parser("train", help="fine-tune the student")
    p.add_argument("--root", default="robot_data")
    p.add_argument("--student", default="yolo26n-depth.pt")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=320, help="train at your deployment resolution")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-depth", type=float, default=10.0)
    p.add_argument("--extra-train", nargs="*", help="extra image dirs (with a sibling depth/ layout) to mix in")
    p.add_argument("--name", default="robot_depth_ft")
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("eval", help="compare models against the pseudo-labels")
    p.add_argument("--root", default="robot_data")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--min-range", type=float, default=0.3)
    p.add_argument("--max-range", type=float, default=3.0)
    p.add_argument("--out", help="write results to this JSON file")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("export", help="export to LiteRT (.tflite)")
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, default=320)
    p.set_defaults(fn=cmd_export)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
