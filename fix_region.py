#!/usr/bin/env python3
'Detect and repair held frames inside selected regions. Use --pick to draw boxes or --box x,y,w,h to specify coordinates.'
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def find_exe(name):
    local = Path(__file__).resolve().parent / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    sys.exit(f'{name} not found. Place it next to this script or add it to PATH.')


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print('Command failed:', " ".join(map(str, cmd)))
        print(r.stderr[-1500:])
        sys.exit(1)


def parse_box(s):
    try:
        x, y, w, h = [int(v) for v in s.split(",")]
    except ValueError:
        sys.exit(f'Invalid box: {s} (expected x,y,w,h, e.g. 240,280,440,540)')
    return x, y, w, h


def clamp_box(box, W, H):
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    x1 -= (x1 - x0) % 2  # عرض و ارتفاع زوج
    y1 -= (y1 - y0) % 2
    return x0, y0, x1, y1


def read_frame(video, idx=None):
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx if idx is not None else total // 2)
    ok, img = cap.read()
    cap.release()
    if not ok:
        sys.exit('Could not read the frame.')
    return img, total


def print_boxes(boxes):
    print('Add these arguments to your command:')
    print("  " + " ".join(f"--box {x},{y},{w},{h}" for x, y, w, h in boxes))


def save_pick_preview(video, boxes):
    'Preview the regions at the beginning, middle and end.'
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tiles = []
    for idx in (0, total // 2, max(0, total - 2)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok:
            continue
        for x, y, w, h in boxes:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 6)
        tiles.append(cv2.resize(img, None, fx=0.5, fy=0.5))
    cap.release()
    out = Path(video).with_name(Path(video).stem + "_box_preview.png")
    cv2.imwrite(str(out), np.hstack(tiles))
    print(f'Region preview (first/middle/last): {out}')


def make_grid(video, frame_idx):
    'Make a coordinate grid with 100-pixel spacing.'
    img, _ = read_frame(video, frame_idx)
    H, W = img.shape[:2]
    for x in range(0, W, 100):
        cv2.line(img, (x, 0), (x, H), (0, 255, 255), 1)
        cv2.putText(img, str(x), (x + 3, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    for y in range(0, H, 100):
        cv2.line(img, (0, y), (W, y), (0, 255, 255), 1)
        cv2.putText(img, str(y), (3, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    out = Path(video).with_name(Path(video).stem + "_grid.png")
    cv2.imwrite(str(out), img)
    print(f'Coordinate grid: {out}')
    print('Read the upper-left and lower-right corners. x,y is the origin and w,h is the size.')
    print('Example: (240,280) to (680,820) gives --box 240,280,440,540.')


def pick_boxes(video, frame_idx):
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print('Tkinter unavailable. Using OpenCV instead.')
        return pick_boxes_cv(video, frame_idx)
    return pick_boxes_tk(video, frame_idx)


def pick_boxes_tk(video, frame_idx):
    import base64
    import tkinter as tk
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # مختصات ماوس دقیقاً پیکسل واقعی بشه
    except Exception:
        pass
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    if not ok:
        sys.exit('Could not read the video.')
    H, W = first.shape[:2]

    root = tk.Tk()
    root.title('Draw a box around the affected subject')
    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    scale = min(1.0, (sw - 80) / W, (sh - 280) / H)
    cw, ch = int(W * scale), int(H * scale)

    st = {"photo": None, "start": None, "rect": None, "pending": None, "boxes": [], "ids": []}
    canvas = tk.Canvas(root, width=cw, height=ch, cursor="cross", highlightthickness=0)
    canvas.pack()
    img_id = canvas.create_image(0, 0, anchor="nw")
    info = tk.StringVar(value='Click and drag, then press Enter or click Add box.')
    tk.Label(root, textvariable=info, font=("Segoe UI", 11)).pack(pady=2)

    def to_real(a, b):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        x0, x1 = (max(0, min(W, int(round(v / scale)))) for v in (x0, x1))
        y0, y1 = (max(0, min(H, int(round(v / scale)))) for v in (y0, y1))
        return x0, y0, x1 - x0, y1 - y0

    def show(i):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(float(i)))
        ok2, f = cap.read()
        if not ok2:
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
            info.set(f"{len(st['boxes'])} boxes added. Draw another or click Done.")

    def undo(_=None):
        if st["pending"] and st["rect"]:
            canvas.delete(st["rect"])
            st["rect"], st["pending"] = None, None
        elif st["boxes"]:
            st["boxes"].pop()
            canvas.delete(st["ids"].pop())

    def done(_=None):
        add()  # اگه کادر کشیده ولی Enter نزده، از دست نره
        root.destroy()

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", drag)
    canvas.bind("<ButtonRelease-1>", release)
    root.bind("<Return>", add)
    root.bind("<BackSpace>", undo)
    root.bind("<Escape>", done)
    root.protocol("WM_DELETE_WINDOW", done)

    tk.Scale(root, from_=0, to=max(0, total - 1), orient="horizontal", length=cw,
             command=show, label='Scrub the frames and include the full range of motion.').pack()
    bar = tk.Frame(root)
    bar.pack(pady=4)
    tk.Button(bar, text='Add box (Enter)', command=add).pack(side="left", padx=6)
    tk.Button(bar, text='Undo (Backspace)', command=undo).pack(side="left", padx=6)
    tk.Button(bar, text='Done (Esc)', command=done).pack(side="left", padx=6)

    start = frame_idx if frame_idx is not None else total // 2
    show(start)
    root.mainloop()
    cap.release()

    boxes = st["boxes"]
    if not boxes:
        sys.exit('No region selected.')
    print_boxes(boxes)
    save_pick_preview(video, boxes)


def pick_boxes_cv(video, frame_idx):
    img, _ = read_frame(video, frame_idx)
    H, W = img.shape[:2]
    scale = min(1.0, 1400 / W, 800 / H)
    small = cv2.resize(img, (int(W * scale), int(H * scale)))
    print('Draw a box and press Enter or Space. Repeat for more boxes. Press Esc to finish.')
    rois = cv2.selectROIs("Draw box", small, showCrosshair=False)
    cv2.destroyAllWindows()
    boxes = [tuple(int(round(v / scale)) for v in r) for r in rois]
    if not boxes:
        sys.exit('No region selected. Press Enter or Space after drawing.')
    print_boxes(boxes)
    save_pick_preview(video, boxes)


def save_preview(frame_path, boxes, out):
    img = cv2.imread(str(frame_path))
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 4)
    cv2.imwrite(str(out), img)


def region_diffs(frames, box):
    x0, y0, x1, y1 = box
    d = np.zeros(len(frames))
    prev = None
    for i, f in enumerate(frames):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]
        img = cv2.GaussianBlur(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (5, 5), 0).astype(np.float32)
        if prev is not None:
            d[i] = np.abs(img - prev).mean()
        prev = img
    return d


def detect_keyframes(d, ratio, min_abs, win, min_gap):
    n = len(d)
    keys = [0]
    for i in range(1, n):
        lo, hi = max(1, i - win), min(n, i + win + 1)
        base = np.percentile(d[lo:hi], 30)
        if d[i] > max(ratio * base, min_abs) and i - keys[-1] >= min_gap:
            keys.append(i)
    return keys


RIFE_EXTRA = []
TIMESTEP = False  # اگه نسخه‌ی RIFE گزینه‌ی -s داشته باشه، فریم مورد نظر مستقیم ساخته می‌شه (تمیزتر)


def rife_mid(rife, model, a, b, out):
    run([rife, "-0", str(a), "-1", str(b), "-o", str(out), "-m", model] + RIFE_EXTRA)


def supports_timestep(rife):
    r = subprocess.run([rife, "-h"], capture_output=True, text=True)
    txt = (r.stdout or "") + (r.stderr or "")
    return any(line.strip().startswith("-s ") for line in txt.splitlines())


def interp_crop(rife, model, a, b, t, out, cache, tmp, tag, depth=3):
    'Use direct timestep interpolation if available, otherwise subdivide recursively.'
    if TIMESTEP:
        run([rife, "-0", str(a), "-1", str(b), "-o", str(out), "-m", model, "-s", f"{t:.4f}"] + RIFE_EXTRA)
        return
    lo, hi = 0.0, 1.0
    lo_img, hi_img = a, b
    for level in range(depth):
        mid = (lo + hi) / 2
        key = (tag, lo, hi)
        if key not in cache:
            f = tmp / f"mid_{tag}_{int(lo * 8)}_{int(hi * 8)}.png"
            rife_mid(rife, model, lo_img, hi_img, f)
            cache[key] = f
        img = cache[key]
        if abs(t - mid) <= 1 / 16 or level == depth - 1:
            shutil.copy(img, out)
            return
        if t < mid:
            hi, hi_img = mid, img
        else:
            lo, lo_img = mid, img


def blend_crop(a, b, t, out):  # فقط برای تست
    A, B = cv2.imread(str(a)), cv2.imread(str(b))
    cv2.imwrite(str(out), cv2.addWeighted(A, 1 - t, B, t, 0))


def lap_var(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def match_sharpness(new, ca, cb, max_amount=2.5, strength=1.0):
    'Match the sharpness of synthesized frames to their neighbors.'
    target = (lap_var(ca) + lap_var(cb)) / 2
    if lap_var(new) >= target:
        return new
    blur = cv2.GaussianBlur(new, (0, 0), 1.4)
    lo, hi = 0.0, max_amount
    best = new
    for _ in range(8):
        amt = (lo + hi) / 2
        cand = cv2.addWeighted(new, 1 + amt, blur, -amt, 0)
        if lap_var(cand) < target:
            lo = amt
        else:
            hi = amt
        best = cand
    if strength < 1.0:
        best = cv2.addWeighted(new, 1 - strength, best, strength, 0)
    return best


def feather_mask(h, w, edge):
    m = np.ones((h, w), np.float32)
    ramp = np.linspace(0, 1, edge + 2, dtype=np.float32)[1:-1]
    m[:edge, :] *= ramp[:, None]
    m[-edge:, :] *= ramp[::-1][:, None]
    m[:, :edge] *= ramp[None, :]
    m[:, -edge:] *= ramp[::-1][None, :]
    return m[:, :, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--box", action="append", default=[], help='x,y,w,h (repeat for multiple regions)')
    ap.add_argument("--pick", action="store_true", help='Select regions with the mouse')
    ap.add_argument("--grid", action="store_true", help='Generate a coordinate grid for manual selection')
    ap.add_argument("--pick-frame", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--engine", choices=["rife", "blend"], default="rife")
    ap.add_argument("--rife", default="rife-ncnn-vulkan.exe")
    ap.add_argument("--model", default="rife-HD")
    ap.add_argument("--ratio", type=float, default=2.2)
    ap.add_argument("--min-abs", type=float, default=0.5, help='Minimum difference for fresh motion')
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--min-gap", type=int, default=2)
    ap.add_argument("--max-gap", type=int, default=12, help='Skip gaps longer than this')
    ap.add_argument("--cut", type=float, default=20.0)
    ap.add_argument("--feather", type=int, default=24, help='Region edge feathering in pixels')
    ap.add_argument("--sharpen-strength", type=float, default=1.0,
                    help='Automatic sharpening strength, from 0 to 1')
    ap.add_argument("--no-sharpen", action="store_true", help='Disable automatic sharpening')
    ap.add_argument("--tta", action="store_true", help='Enable RIFE test-time augmentation')
    ap.add_argument("--uhd", action="store_true", help='Use RIFE UHD mode for large motion or high resolution')
    ap.add_argument("--export-keys", action="store_true",
                    help='Export region keyframes for ComfyUI FILM/RIFE')
    ap.add_argument("--interp-dir", default=None,
                    help='Keyframe export directory containing out_1, out_2, etc.')
    ap.add_argument("--mult", type=int, default=8, help='ComfyUI export/import multiplier (default 8)')
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    if args.tta and "-v4" in args.model:
        print('RIFE v4.x does not support --tta. Continuing without TTA.')
        args.tta = False
    if args.tta:
        RIFE_EXTRA.append("-x")
    if args.uhd:
        RIFE_EXTRA.append("-u")
    video = Path(args.video).resolve()
    if args.grid:
        make_grid(video, args.pick_frame)
        return
    if args.pick:
        pick_boxes(video, args.pick_frame)
        return
    plan_in = None
    if args.interp_dir:
        pj = Path(args.interp_dir) / "plan.json"
        if not pj.exists():
            sys.exit(f'{pj} not found. Run with --export-keys first.')
        plan_in = json.loads(pj.read_text(encoding="utf-8"))
    elif not args.box:
        sys.exit('Select a region with --pick or --box x,y,w,h.')

    out_video = Path(args.out) if args.out else video.with_name(video.stem + "_fixed.mp4")
    work = video.parent / (video.stem + "_work")
    src, dst, tmp = work / "src", work / "dst", work / "tmp"
    for p in (src, dst, tmp):
        shutil.rmtree(p, ignore_errors=True)
        p.mkdir(parents=True)

    ffmpeg = find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    print('Extracting frames ...')
    run([ffmpeg, "-y", "-i", str(video), "-vsync", "0", str(src / "%05d.png")])
    frames = sorted(src.glob("*.png"))
    H, W = cv2.imread(str(frames[0])).shape[:2]
    if plan_in:
        boxes = [tuple(b) for b in plan_in["boxes"]]
    else:
        boxes = [clamp_box(parse_box(b), W, H) for b in args.box]
    print(f'{len(frames)} frames, {fps:.3f} fps, {len(boxes)} regions')

    def pair_ok(d, a, b):
        gap = b - a
        return 2 <= gap <= args.max_gap and d[a + 1:b + 1].max() <= args.cut

    plans = []
    for bi, box in enumerate(boxes, 1):
        d = region_diffs(frames, box)
        if plan_in:
            keys = plan_in["keys"][bi - 1]
            skips = set(plan_in["skips"][bi - 1])
        else:
            keys = detect_keyframes(d, args.ratio, args.min_abs, args.window, args.min_gap)
            skips = {p for p, (a, b) in enumerate(zip(keys[:-1], keys[1:])) if not pair_ok(d, a, b)}
        held = int((d[1:] < 0.15).sum())
        print(f'Region {bi} {box}: {len(keys)} keyframes, {held} of {len(d) - 1} nearly static frames')
        print('  Gaps:', np.diff(keys).tolist())
        plans.append((box, d, keys, skips))

    if args.export_keys:
        root = video.parent / (video.stem + "_comfy")
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir(parents=True)
        for bi, (box, d, keys, skips) in enumerate(plans, 1):
            x0, y0, x1, y1 = box
            ind = root / f"in_{bi}"
            ind.mkdir()
            (root / f"out_{bi}").mkdir()
            for n, k in enumerate(keys):
                cv2.imwrite(str(ind / f"{n:05d}.png"), cv2.imread(str(frames[k]))[y0:y1, x0:x1])
            # نسخه‌ی ویدیویی (بدون افت کیفیت) برای قالب‌هایی که ورودی «ویدیو» می‌خوان
            run([ffmpeg, "-y", "-framerate", "10", "-i", str(ind / "%05d.png"), "-c:v", "libx264",
                 "-crf", "0", "-preset", "veryfast", "-pix_fmt", "yuv444p", str(root / f"keys_{bi}.mp4")])
        (root / "plan.json").write_text(json.dumps({
            "boxes": [list(map(int, p[0])) for p in plans],
            "keys": [list(map(int, p[2])) for p in plans],
            "skips": [sorted(map(int, p[3])) for p in plans],
            "mult": args.mult}), encoding="utf-8")
        shutil.rmtree(work, ignore_errors=True)
        print(f'Keyframes saved in {root}/in_1 (and in_2, etc.). Video version: {root}\\keys_1.mp4')
        print(f'In ComfyUI: Load Images(Path) -> FILM VFI (multiplier {args.mult}) -> Save Image.')
        print(f'Copy ComfyUI results to {root}/out_1 and rerun with --interp-dir "{root}", omitting --export-keys.')
        return

    if args.dry_run:
        prev = work / "preview.png"
        save_preview(frames[len(frames) // 2], boxes, prev)
        print(f'Region preview: {prev}')
        print('Dry run complete. Adjust --min-abs or --ratio to refine detection.')
        return

    for f in frames:
        shutil.copy(f, dst / f.name)

    model = args.model
    if args.engine == "rife" and not plan_in:
        rp = Path(args.rife)
        if rp.is_dir():  # اگه پوشه دادن، exe رو داخلش پیدا کن
            cand = rp / "rife-ncnn-vulkan.exe"
            if cand.exists():
                rp = cand
            elif (rp.parent / "rife-ncnn-vulkan.exe").exists():  # پوشه‌ی مدل داده بودن
                print('Using rife-ncnn-vulkan.exe from the supplied directory.')
                if not Path(model).is_absolute() and not (rp.parent / model).exists():
                    model = rp.name
                rp = rp.parent / "rife-ncnn-vulkan.exe"
        if not rp.is_file():
            sys.exit(f'--rife must point to rife-ncnn-vulkan.exe: {args.rife}')
        args.rife = str(rp.resolve())
        if not Path(model).is_absolute():
            model = str(Path(args.rife).parent / model)
        global TIMESTEP
        TIMESTEP = supports_timestep(args.rife)
        print('Interpolation mode:', 'Direct timestep (-s)' if TIMESTEP else 'Recursive subdivision (this RIFE build lacks -s)')
        if not Path(model).is_dir():
            sys.exit(f'Model directory not found: {model}. Set --model to a model folder next to the executable.')

    for bi, (box, d, keys, skips) in enumerate(plans, 1):
        x0, y0, x1, y1 = box
        pad = args.feather
        jobs = []
        outs = None
        if plan_in:
            mult = int(plan_in["mult"])
            outs = sorted((Path(args.interp_dir) / f"out_{bi}").glob("*.png"))
            need = (len(keys) - 1) * mult + 1
            if len(outs) != need:
                sys.exit(f'In out_{bi} expected {need} images, found {len(outs)}. Verify the ComfyUI multiplier is {mult} and the folder contains only this run.')
        for p, (a, b) in enumerate(zip(keys[:-1], keys[1:])):
            gap = b - a
            if p in skips:
                continue
            jobs += [(a, b, m, m / gap, p) for m in range(1, gap)]
        print(f'Region {bi}: {len(jobs)} frames to generate')
        cache, cropcache = {}, {}
        mask = feather_mask(y1 - y0, x1 - x0, pad)

        def crop_of(idx):
            if idx not in cropcache:
                p = tmp / f"crop{bi}_{idx:05d}.png"
                cv2.imwrite(str(p), cv2.imread(str(frames[idx]))[y0:y1, x0:x1])
                cropcache[idx] = p
            return cropcache[idx]

        for k, (a, b, m, t, p) in enumerate(jobs, 1):
            outcrop = tmp / f"new{bi}_{a + m:05d}.png"
            ca, cb = crop_of(a), crop_of(b)
            if outs is not None:
                j = min(max(int(round(t * mult)), 1), mult - 1)
                shutil.copy(outs[p * mult + j], outcrop)
            elif args.engine == "rife":
                interp_crop(args.rife, model, ca, cb, t, outcrop, cache, tmp, f"{bi}_{a}_{b}")
            else:
                blend_crop(ca, cb, t, outcrop)
            tgt = dst / frames[a + m].name
            full = cv2.imread(str(tgt)).astype(np.float32)
            new = cv2.imread(str(outcrop)).astype(np.float32)
            if new.shape[:2] != (y1 - y0, x1 - x0):
                new = cv2.resize(new, (x1 - x0, y1 - y0))
            if not args.no_sharpen:
                new = match_sharpness(new.astype(np.uint8), cv2.imread(str(ca)), cv2.imread(str(cb)), strength=args.sharpen_strength).astype(np.float32)
            region = full[y0:y1, x0:x1]
            full[y0:y1, x0:x1] = new * mask + region * (1 - mask)
            cv2.imwrite(str(tgt), np.clip(full, 0, 255).astype(np.uint8))
            if k % 10 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}")

    print('Encoding final video ...')
    run([ffmpeg, "-y", "-framerate", f"{fps}", "-i", str(dst / "%05d.png"), "-i", str(video),
         "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-crf", "12", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-c:a", "copy", str(out_video)])
    if not args.keep:
        shutil.rmtree(work, ignore_errors=True)
    print('Finished:', out_video)


if __name__ == "__main__":
    main()
