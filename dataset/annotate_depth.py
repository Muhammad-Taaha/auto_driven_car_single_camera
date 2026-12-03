#!/usr/bin/env python3
"""Turn 'object at a known distance' clips into sparse METRIC depth ground truth.

Input layout (what you have):   dataset/half-meter/*.mp4|jpg   dataset/1meter/...   dataset/1.5meter/...   dataset/2meter/...
The folder name is the tape-measured distance. For every sampled frame you mark the object (drag a box;
GrabCut refines it into a mask) and every mask pixel gets the folder's distance. Everything else is 0 = unknown.

Output (read directly by:  pipeline.py eval-gt --format folder --dataset <out>):
    images/<stem>.jpg   depth/<stem>.npy (float32 metres, 0 = unknown)   masks/  overlay/  labels.csv  contact_sheet_*.jpg

What this is: a handful of real metric measurements, good for checking whether a model's metres are right.
What it is not: dense depth. It cannot teach a model the shape of a scene.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

VERSION = "2.0-fixed-5tuple"

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".m4v"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
MIN_MASK_PX = 300
CSV_FIELDS = ["stem", "folder", "source", "frame", "distance_m", "object", "mask_px", "method"]
DEFAULT_OBJECTS = ["single brick", "multiple bricks", "light pole", "water bottle"]


# --------------------------------------------------------------------------- distances / discovery
def parse_distance(name):
    """'half-meter' -> 0.5, '1meter' -> 1.0, '1.5meter' -> 1.5, '50cm' -> 0.5. None if unreadable."""
    n = name.lower().replace("_", ".")
    if "half" in n:
        return 0.5
    m = re.search(r"(\d+(?:\.\d+)?)", n)
    if not m:
        return None
    v = float(m.group(1))
    if "cm" in n:
        v /= 100.0
    return v if 0.05 <= v <= 30 else None


def discover(src, overrides, skip=None):
    groups = []
    for d in sorted(p for p in Path(src).iterdir() if p.is_dir() and not p.name.startswith(".")):
        if skip and d.resolve() == Path(skip).resolve():
            continue
        dist = overrides.get(d.name, parse_distance(d.name))
        files = sorted(f for f in d.rglob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXT | IMAGE_EXT)
        groups.append((d, dist, files))
    return groups


def fit_width(img, w):
    h, wi = img.shape[:2]
    return img if wi <= w else cv2.resize(img, (w, int(round(h * w / wi))), interpolation=cv2.INTER_AREA)


def iter_frames(files, a):
    """Yield (source_file, frame_id, image). Videos: evenly spaced frames; images: evenly spaced subset."""
    images = [f for f in files if f.suffix.lower() in IMAGE_EXT]
    if len(images) > a.max_images:
        images = [images[i] for i in np.unique(np.linspace(0, len(images) - 1, a.max_images).astype(int))]
    for f in files:
        if f.suffix.lower() in VIDEO_EXT:
            cap = cv2.VideoCapture(str(f))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if n <= 0:
                cap.release()
                print(f"  cannot read frame count of {f.name}, skipping")
                continue
            idx = np.unique(np.linspace(int(n * 0.05), int(n * 0.95), a.frames).astype(int))
            for i in idx:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, img = cap.read()
                if ok:
                    yield f, int(i), fit_width(img, a.width)
            cap.release()
        elif f in images:
            img = cv2.imread(str(f))
            if img is not None:
                yield f, 0, fit_width(img, a.width)


# --------------------------------------------------------------------------- segmentation
def largest_component(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return mask
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def segment_box(img, box, iters=5):
    """GrabCut inside box=(x0,y0,x1,y1). Falls back to the inner 70% of the box if GrabCut fails."""
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    fallback = np.zeros((h, w), bool)
    mx, my = int(0.15 * (x1 - x0)), int(0.15 * (y1 - y0))
    fallback[y0 + my:y1 - my, x0 + mx:x1 - mx] = True
    try:
        m = np.zeros((h, w), np.uint8)
        cv2.grabCut(img, m, (x0, y0, x1 - x0, y1 - y0), np.zeros((1, 65)), np.zeros((1, 65)), iters,
                    cv2.GC_INIT_WITH_RECT)
        mask = largest_component((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD))
    except cv2.error:
        return fallback, "box"
    if mask.sum() < 0.05 * (x1 - x0) * (y1 - y0):
        return fallback, "box"
    return mask, "grabcut"


def clamp_box(box, shape):
    h, w = shape[:2]
    x0, x1 = sorted((int(np.clip(box[0], 0, w - 1)), int(np.clip(box[2], 0, w - 1))))
    y0, y1 = sorted((int(np.clip(box[1], 0, h - 1)), int(np.clip(box[3], 0, h - 1))))
    return (x0, y0, x1, y1) if x1 - x0 >= 10 and y1 - y0 >= 10 else None


def interior(mask, erode):
    """Drop edge pixels: depth maps blend object and background there, which would corrupt the score."""
    if erode > 0:
        er = cv2.erode(mask.astype(np.uint8), np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)) > 0
        if er.sum() >= MIN_MASK_PX:
            return er
    return mask


# --------------------------------------------------------------------------- saving
def overlay_of(img, mask, text):
    o = img.copy()
    o[mask] = (0.45 * o[mask] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.putText(o, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3)
    cv2.putText(o, text, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1)
    return o


def save_sample(out, stem, img, mask, dist, obj=""):
    for sub in ("images", "depth", "masks", "overlay"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    np.save(out / "depth" / f"{stem}.npy", np.where(mask, dist, 0.0).astype(np.float32))
    cv2.imwrite(str(out / "masks" / f"{stem}.png"), mask.astype(np.uint8) * 255)
    cv2.imwrite(str(out / "overlay" / f"{stem}.jpg"), overlay_of(img, mask, f"{dist:g} m {obj}".strip()))


# --------------------------------------------------------------------------- interactive box picker
def pick_gui(img, title, iters, prev_box=None, objects=None, cur_obj=None):
    """-> (action, box, mask, method, object). action: accept | all | skip | quit.

    prev_box pre-draws the previous frame's box (Enter alone accepts it). With `objects`, keys 1..n choose the
    object type, which stays selected for following frames; Enter is refused until one is chosen."""
    win = "annotate_depth"
    st = {"p0": None, "p1": None, "drag": False, "mask": None, "box": None, "method": None, "obj": cur_obj}
    objects = objects or []
    box0 = clamp_box(prev_box, img.shape) if prev_box else None
    if box0:
        st.update(p0=box0[:2], p1=box0[2:], box=box0)
        st["mask"], st["method"] = segment_box(img, box0, iters)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            st.update(p0=(x, y), p1=(x, y), drag=True, mask=None, box=None)
        elif ev == cv2.EVENT_MOUSEMOVE and st["drag"]:
            st["p1"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP and st["drag"]:
            st["drag"], st["p1"] = False, (x, y)
            box = clamp_box((*st["p0"], *st["p1"]), img.shape)
            if box:
                st["box"] = box
                st["mask"], st["method"] = segment_box(img, box, iters)

    try:
        cv2.namedWindow(win)
    except cv2.error as e:
        sys.exit(
            "Cannot open an OpenCV window (no GUI backend).\n"
            f"  underlying error: {e}\n"
            "Fix one of:\n"
            "  export QT_QPA_PLATFORM=xcb        # Wayland session, force X11/XWayland\n"
            "  ssh -X ...                        # remote, forward X11\n"
            "or use the non-interactive --box flow instead."
        )
    cv2.setMouseCallback(win, on_mouse)
    keys = "  ".join(f"{i + 1}={o}" for i, o in enumerate(objects))
    help1 = "drag a box around the object | Enter=accept  a=accept+reuse box for rest of this video clip"
    help2 = "r=redo  s=skip frame  q=quit and save" + (f" | {keys}" if keys else "")
    while True:
        view = img.copy()
        if st["mask"] is not None:
            view[st["mask"]] = (0.5 * view[st["mask"]] + 0.5 * np.array([0, 255, 0])).astype(np.uint8)
        if st["p0"] and st["p1"]:
            cv2.rectangle(view, st["p0"], st["p1"], (0, 200, 255), 2)
        need_obj = bool(objects) and st["obj"] is None
        status = ("PRESS A NUMBER KEY TO CHOOSE THE OBJECT" if need_obj else
                  f"object: {st['obj']}" if objects else "")
        for k, t in enumerate((title, help1, help2, status)):
            if not t:
                continue
            col = (0, 0, 255) if (k == 3 and need_obj) else (255, 255, 255)
            cv2.putText(view, t, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(view, t, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            return "quit", None, None, None, st["obj"]
        if objects and ord("1") <= k < ord("1") + len(objects):
            st["obj"] = objects[k - ord("1")]
        elif k in (13, 32, ord("a")) and st["mask"] is not None and not need_obj:
            return ("all" if k == ord("a") else "accept"), st["box"], st["mask"], st["method"], st["obj"]
        elif k == ord("r"):
            st.update(p0=None, p1=None, mask=None, box=None)
        elif k == ord("s"):
            return "skip", None, None, None, st["obj"]
        elif k in (ord("q"), 27):
            return "quit", None, None, None, st["obj"]


# --------------------------------------------------------------------------- review
def contact_sheets(out, cols=4, per_page=24, thumb=300):
    out = Path(out)
    stems = sorted(p.stem for p in (out / "images").glob("*.jpg"))
    if not stems:
        return []
    for old in out.glob("contact_sheet_*.jpg"):
        old.unlink()
    pages = []
    for pi in range(0, len(stems), per_page):
        tiles = []
        for s in stems[pi:pi + per_page]:
            o = cv2.imread(str(out / "overlay" / f"{s}.jpg"))
            if o is None:
                continue
            o = cv2.resize(o, (thumb, int(o.shape[0] * thumb / o.shape[1])))
            tiles.append(cv2.copyMakeBorder(o, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40)))
        if not tiles:
            continue
        hmax = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        path = out / f"contact_sheet_{pi // per_page + 1:02d}.jpg"
        cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        pages.append(path)
    return pages


def summarize(out):
    out = Path(out)
    rows = []
    for p in sorted((out / "depth").glob("*.npy")):
        if not (out / "images" / f"{p.stem}.jpg").exists():
            continue
        d = np.load(p)
        v = d[d > 0]
        if v.size:
            rows.append((float(np.median(v)), int(v.size)))
    if not rows:
        print("No labelled frames.")
        return
    print("\nlabelled frames per distance (mask pixels = median per frame):")
    for dist in sorted({round(r[0], 3) for r in rows}):
        px = [r[1] for r in rows if round(r[0], 3) == dist]
        print(f"  {dist:>5g} m : {len(px):3d} frames, ~{int(np.median(px))} px each")


# --------------------------------------------------------------------------- commands
def cmd_annotate(a):
    src, out = Path(a.src), Path(a.out)
    overrides = {}
    for item in a.distances or []:
        k, v = item.split("=", 1)
        overrides[k] = float(v)
    groups = discover(src, overrides, skip=out)
    if not groups:
        sys.exit(f"No sub-folders in {src}.")
    print(f"annotate_depth.py  VERSION = {VERSION}")
    print(f"Found in {src}:")
    for d, dist, files in groups:
        nv = sum(f.suffix.lower() in VIDEO_EXT for f in files)
        print(f"  {d.name:<20} -> {('%g m' % dist) if dist is not None else 'DISTANCE NOT UNDERSTOOD (skipped; use --distances name=metres)'}"
              f"   {nv} video(s), {len(files) - nv} image(s)")
    groups = [g for g in groups if g[1] is not None and g[2]]
    if not groups:
        sys.exit("Nothing usable found.")
    box_frac = [float(v) for v in a.box.split(",")] if a.box else None
    box_obj = a.box_object or (a.objects[0] if a.objects and len(a.objects) == 1 else "")
    if box_frac is None:
        print("\nInteractive mode: a window will show each frame. Drag a box around the object, check the green "
              "mask, choose the object type with 1..N, press Enter.\nIf the camera does not move inside a clip, "
              "press 'a' once to reuse that box for the rest of the clip.")

    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "labels.csv"
    new_file = not csv_path.exists()
    n_new = 0
    with open(csv_path, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            wr.writeheader()
        quit_now = False
        for folder, dist, files in groups:
            sticky, sticky_obj, last_src = None, None, None
            for f, fid, img in iter_frames(files, a):
                stem = re.sub(r"[^A-Za-z0-9.]+", "-", f"d{dist:g}m_{folder.name}_{f.stem}_{fid:05d}")
                if (out / "depth" / f"{stem}.npy").exists() and not a.overwrite:
                    continue
                if f != last_src:
                    sticky, sticky_obj, last_src = None, None, f
                obj = ""
                if box_frac:
                    h, w = img.shape[:2]
                    box = clamp_box((box_frac[0] * w, box_frac[1] * h, box_frac[2] * w, box_frac[3] * h), img.shape)
                    mask, method = segment_box(img, box, a.iters)
                    obj = box_obj
                elif sticky:
                    mask, method = segment_box(img, sticky, a.iters)
                    obj = sticky_obj or ""
                else:
                    act, box, mask, method, obj = pick_gui(
                        img,
                        f"{folder.name} ({dist:g} m) | {f.name} frame {fid}",
                        a.iters,
                        objects=a.objects,
                        cur_obj=sticky_obj,
                    )
                    if act == "quit":
                        quit_now = True
                        break
                    if act == "skip":
                        continue
                    if obj:
                        sticky_obj = obj
                    if act == "all":
                        sticky = box
                final = interior(mask, a.erode)
                if final.sum() < MIN_MASK_PX:
                    print(f"  skipped {stem}: mask too small ({int(final.sum())} px)")
                    continue
                save_sample(out, stem, img, final, dist + a.offset, obj or "")
                wr.writerow({"stem": stem, "folder": folder.name, "source": f.name, "frame": fid,
                             "distance_m": dist + a.offset, "object": obj or "",
                             "mask_px": int(final.sum()), "method": method})
                fh.flush()
                n_new += 1
            if quit_now:
                break
    if box_frac is None:
        cv2.destroyAllWindows()
    print(f"\nSaved {n_new} new labelled frames to {out}")
    summarize(out)
    for p in contact_sheets(out):
        print("review sheet:", p)
    print("\nOpen the contact sheet(s) and check the green masks. To drop a bad frame, delete its file in "
          f"{out}/images/ and run:  python annotate_depth.py review --out {out}")


def cmd_review(a):
    summarize(a.out)
    pages = contact_sheets(a.out)
    for p in pages:
        print("review sheet:", p)
    if not pages:
        print("Nothing to review.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("annotate", help="mark objects and write sparse metric depth labels")
    p.add_argument("--src", required=True, help="folder holding the distance folders (half-meter, 1meter, ...)")
    p.add_argument("--out", required=True, help="output dataset folder (keep it OUTSIDE --src)")
    p.add_argument("--distances", nargs="*", help="override a folder's distance, e.g. 'half-meter=0.5'")
    p.add_argument("--frames", type=int, default=12, help="frames sampled per video")
    p.add_argument("--max-images", type=int, default=40, help="max still images used per folder")
    p.add_argument("--width", type=int, default=640, help="max frame width (matches the pipeline)")
    p.add_argument("--box", help="x0,y0,x1,y1 as fractions of the frame, applied to every frame (no window). "
                                 "Example: 0.3,0.2,0.7,0.95")
    p.add_argument("--box-object", default="", help="object name to record when --box is used (non-interactive)")
    p.add_argument("--objects", nargs="*", default=DEFAULT_OBJECTS,
                   help="object names to choose between with number keys in the GUI (default: %(default)s)")
    p.add_argument("--erode", type=int, default=4, help="shrink each mask by N px to drop blended edge pixels")
    p.add_argument("--offset", type=float, default=0.0, help="metres added to every folder distance")
    p.add_argument("--iters", type=int, default=5, help="GrabCut iterations")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(fn=cmd_annotate)

    p = sub.add_parser("review", help="rebuild the contact sheets and summary")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_review)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
