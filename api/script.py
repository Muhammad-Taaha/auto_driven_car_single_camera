#!/usr/bin/env python3
"""Run the distilled YOLO26 depth student on a laptop (webcam or video file).

Shows: camera image | colour depth map, with
  - the median distance at the image centre (crosshair)
  - the distance under your mouse cursor (hover over anything)
  - FPS
  - preprocessing status (gamma / CLAHE are applied to the model input only;
    the left panel always shows the raw camera frame)

Preprocessing order (on the L channel of LAB, so colours are not distorted):
  1. gamma correction   (out = in ** (1/gamma); gamma > 1 brightens, < 1 darkens)
  2. CLAHE              (local contrast normalisation)

Keys:  q = quit   s = save side-by-side PNG   space = pause
       c = toggle CLAHE      g = toggle gamma      [ / ] = gamma down / up by 0.1

Examples:
  python run_depth_laptop.py --model models/best_ft_default.tflite --source 0 --clahe --gamma 1.4
  python run_depth_laptop.py --model models/best_ft_default.tflite --source test.mp4 --out result.mp4
  python run_depth_laptop.py --model models/yolo26n-depth.pt --source 0 --scale 0.65 --clahe --smooth 0.5

Install:  pip install ultralytics opencv-python
(.tflite files also need the LiteRT / TFLite runtime; ultralytics will tell you if it is missing.)
"""
import argparse
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

EPS = 1e-3
GAMMA_MIN, GAMMA_MAX, GAMMA_STEP, GAMMA_DEFAULT_ON = 0.3, 3.0, 0.1, 1.5


def to_numpy(result):
    return np.squeeze(result.depth.data.cpu().numpy().astype(np.float32))


def resize_like(arr, shape):
    if arr.shape == tuple(shape):
        return arr
    return cv2.resize(arr, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def colorize(depth, dmin, dmax):
    norm = np.clip((depth - dmin) / max(dmax - dmin, EPS), 0, 1)
    color = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[~np.isfinite(depth) | (depth <= 0)] = 0
    return color


def make_clahe(clip, tile):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))


def make_gamma_lut(gamma):
    """256-entry lookup table: out = 255 * (in/255) ** (1/gamma)."""
    inv = 1.0 / max(gamma, 1e-6)
    return (255.0 * (np.arange(256) / 255.0) ** inv).clip(0, 255).astype(np.uint8)


def gamma_active(gamma):
    return abs(gamma - 1.0) > 1e-6


def preprocess(frame_bgr, gamma_lut, clahe, do_gamma, do_clahe):
    """Gamma then CLAHE on the L channel of LAB. Returns frame unchanged if both are off."""
    if not (do_gamma or do_clahe):
        return frame_bgr
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if do_gamma:
        l = cv2.LUT(l, gamma_lut)
    if do_clahe:
        l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def patch_median(depth, cx, cy, r):
    h, w = depth.shape
    patch = depth[max(0, cy - r):min(h, cy + r + 1), max(0, cx - r):min(w, cx + r + 1)]
    patch = patch[np.isfinite(patch) & (patch > 0)]
    return float(np.median(patch)) if patch.size else float("nan")


def put(img, text, org, scale=0.6):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to .pt or .tflite depth model")
    ap.add_argument("--source", default="0", help="webcam index (0, 1, ...) or a video file path")
    ap.add_argument("--imgsz", type=int, default=320, help="model input size (student was trained at 320)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply predicted depth by this (set from your tape-measure check)")
    ap.add_argument("--min-depth", type=float, default=0.5, help="colour map near limit (m)")
    ap.add_argument("--max-depth", type=float, default=4.0, help="colour map far limit (m)")
    ap.add_argument("--width", type=int, default=640, help="display width of each panel")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="temporal smoothing 0-0.9 (0 = off, higher = steadier but laggier)")
    ap.add_argument("--patch", type=int, default=15, help="half-size of the centre patch in pixels")
    ap.add_argument("--clahe", action="store_true",
                    help="start with CLAHE on the model input (toggle with 'c')")
    ap.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit (1-4 typical)")
    ap.add_argument("--clahe-tile", type=int, default=8, help="CLAHE tile grid size (NxN)")
    ap.add_argument("--gamma", type=float, default=1.0,
                    help="gamma correction on the model input; 1.0 = off, >1 brightens, <1 darkens "
                         "(toggle with 'g', adjust with '[' and ']')")
    ap.add_argument("--out", help="optional output video path (mp4)")
    args = ap.parse_args()

    if not 0.0 <= args.smooth < 1.0:
        sys.exit("--smooth must be in [0, 1)")
    if not GAMMA_MIN <= args.gamma <= GAMMA_MAX:
        sys.exit(f"--gamma must be in [{GAMMA_MIN}, {GAMMA_MAX}]")

    clahe = make_clahe(args.clahe_clip, args.clahe_tile)
    use_clahe = args.clahe
    gamma = args.gamma
    gamma_saved = gamma if gamma_active(gamma) else GAMMA_DEFAULT_ON
    gamma_lut = make_gamma_lut(gamma)

    model = YOLO(args.model, task="depth")
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"Cannot open source: {args.source}")

    writer = None
    state = {"mx": -1, "my": -1}
    win = "depth (q quit, s save, space pause, c clahe, g gamma, [ ] gamma -/+)"
    cv2.namedWindow(win)

    def on_mouse(event, x, y, flags, param):
        state["mx"], state["my"] = x, y

    cv2.setMouseCallback(win, on_mouse)

    prev_log = None
    paused = False
    last_panel = None
    view = None
    fps, t_prev, n_saved = 0.0, time.time(), 0

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w != args.width:
                frame = cv2.resize(frame, (args.width, int(round(h * args.width / w))))
            h, w = frame.shape[:2]

            # Preprocessing affects only what the model sees; display uses the raw frame
            do_gamma = gamma_active(gamma)
            model_in = preprocess(frame, gamma_lut, clahe, do_gamma, use_clahe)
            res = model(model_in, imgsz=args.imgsz, verbose=False)[0]
            depth = resize_like(to_numpy(res), (h, w)) * args.scale
            depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)

            if args.smooth > 0:
                log_d = np.log(np.clip(depth, EPS, None))
                if prev_log is None or prev_log.shape != log_d.shape:
                    prev_log = log_d
                else:
                    prev_log = args.smooth * prev_log + (1 - args.smooth) * log_d
                depth = np.exp(prev_log)

            cam = frame.copy()
            dep_vis = colorize(depth, args.min_depth, args.max_depth)

            cx, cy = w // 2, h // 2
            centre = patch_median(depth, cx, cy, args.patch)
            for img in (cam, dep_vis):
                cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 24, 2)
            put(dep_vis, f"centre: {centre:.2f} m", (10, 28))
            put(dep_vis, f"range {args.min_depth:g}-{args.max_depth:g} m (red=near, blue=far)", (10, h - 12), 0.5)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now
            gamma_txt = f"{gamma:.2f}" if do_gamma else "OFF"
            put(cam, f"{fps:.1f} FPS", (10, 28))
            put(cam, f"gamma: {gamma_txt} | CLAHE: {'ON' if use_clahe else 'OFF'}", (10, 54), 0.5)

            last_panel = (cam, dep_vis, depth)
            if args.out and writer is None:
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(cap.get(cv2.CAP_PROP_FPS) or 20.0, 1.0), (w * 2, h))

        if last_panel is not None:
            cam, dep_vis, depth = last_panel
            h, w = depth.shape
            view = np.hstack([cam, dep_vis])
            mx, my = state["mx"], state["my"]
            if 0 <= my < h and mx >= 0:
                px = mx % w
                d = patch_median(depth, px, my, 3)
                cv2.drawMarker(view, (px, my), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
                cv2.drawMarker(view, (px + w, my), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
                put(view, f"cursor: {d:.2f} m", (w + 10, 54))
            cv2.imshow(win, view)
            if writer is not None and not paused:
                writer.write(view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("c"):
            use_clahe = not use_clahe
            prev_log = None  # reset smoothing so old depth does not bleed in
            print(f"CLAHE {'ON' if use_clahe else 'OFF'}")
        if key == ord("g"):
            if gamma_active(gamma):
                gamma_saved, gamma = gamma, 1.0
            else:
                gamma = gamma_saved
            gamma_lut = make_gamma_lut(gamma)
            prev_log = None
            print(f"gamma {gamma:.2f}" if gamma_active(gamma) else "gamma OFF")
        if key in (ord("["), ord("]")):
            step = GAMMA_STEP if key == ord("]") else -GAMMA_STEP
            gamma = float(np.clip(round(gamma + step, 2), GAMMA_MIN, GAMMA_MAX))
            gamma_saved = gamma if gamma_active(gamma) else gamma_saved
            gamma_lut = make_gamma_lut(gamma)
            prev_log = None
            print(f"gamma {gamma:.2f}")
        if key == ord("s") and view is not None:
            name = f"depth_capture_{n_saved:03d}.png"
            cv2.imwrite(name, view)
            print(f"saved {name}")
            n_saved += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"saved {args.out}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()