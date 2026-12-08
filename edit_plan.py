#!/usr/bin/env python3
'Review or edit shot regions in shots_plan.json. Use --list to inspect shots.'
import argparse
import base64
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


def load_plan(plan_path):
    return json.loads(plan_path.read_text(encoding="utf-8"))


def shot_range_from_csv(scan_dir, shot):
    rp = scan_dir / "shots_report.csv"
    if not rp.exists():
        return None
    for r in csv.DictReader(open(rp, encoding="utf-8-sig")):
        if int(r["shot"]) == shot:
            return int(r["start_frame"]), int(r["end_frame"])
    return None


def clamp_box(b, W, H):
    x, y, w, h = b
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    x1 -= (x1 - x0) % 2
    y1 -= (y1 - y0) % 2
    return [x0, y0, x1 - x0, y1 - y0]


def save_preview(video, scan_dir, shot, fa, fb, boxes):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for fi in (fa, (fa + fb) // 2, fb):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, img = cap.read()
        if not ok:
            continue
        for x, y, w, h in boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 6)
        tiles.append(cv2.resize(img, None, fx=0.5, fy=0.5))
    cap.release()
    if tiles:
        out = scan_dir / "preview" / f"shot_{shot:04d}_EDITED.jpg"
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f'Preview (first, middle and last frame): {out}')


def pick_in_range(video, f0, f1, existing):
    import tkinter as tk
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    cap = cv2.VideoCapture(str(video))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    root = tk.Tk()
    root.title('Draw a new box around the subject')
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    scale = min(1.0, (sw - 80) / W, (sh - 280) / H)
    cw, ch = int(W * scale), int(H * scale)
    st = {"photo": None, "start": None, "rect": None, "pending": None, "boxes": [], "ids": []}
    canvas = tk.Canvas(root, width=cw, height=ch, cursor="cross", highlightthickness=0)
    canvas.pack()
    img_id = canvas.create_image(0, 0, anchor="nw")
    for x, y, w, h in existing:  # کادر قدیمی (فقط مرجع)
        canvas.create_rectangle(x * scale, y * scale, (x + w) * scale, (y + h) * scale,
                                outline="yellow", dash=(6, 4), width=2)
    info = tk.StringVar(value='Draw a box and press Enter. Yellow boxes show previous selections.')
    tk.Label(root, textvariable=info, font=("Segoe UI", 11)).pack(pady=2)

    def to_real(a, b):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        x0, x1 = (max(0, min(W, int(round(v / scale)))) for v in (x0, x1))
        y0, y1 = (max(0, min(H, int(round(v / scale)))) for v in (y0, y1))
        return x0, y0, x1 - x0, y1 - y0

    def show(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(float(i)))
        ok, f = cap.read()
        if not ok:
            return
        f = cv2.resize(f, (cw, ch), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".png", f)
        st["photo"] = tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
        canvas.itemconfigure(img_id, image=st["photo"])
        canvas.tag_lower(img_id)

    def press(e):
        st["start"] = (e.x, e.y)
        if st["rect"]:
            canvas.delete(st["rect"])
        st["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=2)
        st["pending"] = None

    def drag(e):
        if st["start"] is None:
            return
        canvas.coords(st["rect"], st["start"][0], st["start"][1], e.x, e.y)
        x, y, w, h = to_real(st["start"], (e.x, e.y))
        info.set(f'--box {x},{y},{w},{h}   (Enter to add)')

    def release(e):
        if st["start"] is None:
            return
        box = to_real(st["start"], (e.x, e.y))
        st["start"] = None
        if box[2] > 10 and box[3] > 10:
            st["pending"] = box
        else:
            canvas.delete(st["rect"])
            st["rect"] = None

    def add(_=None):
        if st["pending"]:
            st["boxes"].append(st["pending"])
            canvas.itemconfigure(st["rect"], outline="lime")
            st["ids"].append(st["rect"])
            st["rect"], st["pending"] = None, None
            info.set(f"{len(st['boxes'])} new boxes added.")

    def undo(_=None):
        if st["pending"] and st["rect"]:
            canvas.delete(st["rect"])
            st["rect"], st["pending"] = None, None
        elif st["boxes"]:
            st["boxes"].pop()
            canvas.delete(st["ids"].pop())

    def done(_=None):
        add()
        root.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    root.bind("<Return>", add)
    root.bind("<BackSpace>", undo)
    root.bind("<Escape>", done)
    root.protocol("WM_DELETE_WINDOW", done)
    tk.Scale(root, from_=f0, to=f1, orient="horizontal", length=cw, command=show,
             label='Scrub the shot and include the full range of motion.').pack()
    bar = tk.Frame(root)
    bar.pack(pady=4)
    tk.Button(bar, text='Add box (Enter)', command=add).pack(side="left", padx=6)
    tk.Button(bar, text='Undo (Backspace)', command=undo).pack(side="left", padx=6)
    tk.Button(bar, text='Done (Esc)', command=done).pack(side="left", padx=6)
    show((f0 + f1) // 2)
    root.mainloop()
    cap.release()
    return st["boxes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--plan", default=None, help='Default: <video>_scan/shots_plan.json')
    ap.add_argument("--shot", type=int, default=None)
    ap.add_argument("--box", action="append", default=[], help='x,y,w,h (repeat for multiple regions)')
    ap.add_argument("--remove", action="store_true", help='Remove regions from this shot')
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    scan_dir = video.with_name(video.stem + "_scan")
    plan_path = Path(args.plan) if args.plan else scan_dir / "shots_plan.json"
    if not plan_path.exists():
        sys.exit(f'{plan_path} not found. Run scan_shots.py first.')
    plan = load_plan(plan_path)

    if args.list:
        for sh in plan["shots"]:
            print(f"Shot {sh['shot']:4d}  frame {sh['start_frame']}-{sh['end_frame']}  {sh.get('box_classes')}  {sh['boxes']}")
        return
    if args.shot is None:
        sys.exit('Use --shot NUMBER or --list.')

    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    entry = next((s for s in plan["shots"] if s["shot"] == args.shot), None)
    if entry:
        fa, fb = entry["start_frame"], entry["end_frame"]
    else:
        rng = shot_range_from_csv(scan_dir, args.shot)
        if not rng:
            sys.exit(f'Shot {args.shot} was not found in the plan or shots_report.csv.')
        fa, fb = rng
    old = entry["boxes"] if entry else []

    if args.remove:
        new = []
    elif args.box:
        new = []
        for b in args.box:
            try:
                new.append(clamp_box(tuple(int(v) for v in b.split(",")), W, H))
            except ValueError:
                sys.exit(f'Invalid box: {b} (expected x,y,w,h)')
    else:
        try:
            import tkinter  # noqa: F401
        except ImportError:
            sys.exit('Tkinter unavailable. Use --box x,y,w,h.')
        new = [clamp_box(b, W, H) for b in pick_in_range(video, fa, fb, old)]
        if not new:
            sys.exit('No box selected. Plan unchanged.')

    shutil.copy(plan_path, plan_path.with_suffix(".json.bak"))
    plan["shots"] = [s for s in plan["shots"] if s["shot"] != args.shot]
    if new:
        plan["shots"].append({"shot": args.shot, "start_frame": fa, "end_frame": fb, "class": "ISOLATED",
                              "boxes": new, "box_classes": ["ISOLATED"] * len(new)})
        plan["shots"].sort(key=lambda s: s["shot"])
        save_preview(video, scan_dir, args.shot, fa, fb, new)
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f'Shot {args.shot}: {len(old)} old boxes -> {len(new)} new boxes. Plan saved.')
    if new:
        print('Boxes:', new)
    # اگه خروجی قبلی این شات توی پوشه‌ی batch هست، باید پاک بشه تا دوباره انجام بشه
    for d in video.parent.glob(f"{video.stem}_batch/s{args.shot:04d}_b*"):
        shutil.rmtree(d, ignore_errors=True)
        print(f'Removed previous result: {d.name}')


if __name__ == "__main__":
    main()
