#!/usr/bin/env python3
"""
alpha_mask.py - step 1: isolate the subject from an alpha .mov (everything else becomes transparent).

  python alpha_mask.py "E:\\folder\\clip.mov"            one footage (draw a box around the subject)
  python alpha_mask.py "E:\\folder" --pick-only           all .mov in the folder: only save the boxes
  python alpha_mask.py "E:\\folder" --no-gui              unattended: skip footage without saved boxes

Output (in --work, default: next to the script/work): <name>_<code>/s0001_p1/{rgba/, meta.json, check.jpg}
Needs: ffmpeg/ffprobe next to the script or in PATH, opencv-python, numpy, tkinter.
"""
import argparse
import base64
import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import sys
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass


def find_exe(name):
    local = Path(__file__).resolve().parent / name
    if local.exists():
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    sys.exit(f"{name} not found. Put it next to this script or add it to PATH.")


def imwrite(path, img, ext, params):
    """cv2.imwrite fails on non-ASCII Windows paths; this version works."""
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise RuntimeError(f"Could not write: {path}")
    Path(path).write_bytes(buf.tobytes())


def probe(video):
    ffprobe = find_exe("ffprobe.exe" if sys.platform.startswith("win") else "ffprobe")
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames,duration", "-of", "json", str(video)],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        s = json.loads(r.stdout)["streams"][0]
    except Exception:
        sys.exit(f"Could not read video: {video}\n{r.stderr[-500:]}")
    num, den = s["r_frame_rate"].split("/")
    fps = float(num) / float(den or 1)
    nb = str(s.get("nb_frames", ""))
    n = int(nb) if nb.isdigit() else int(round(float(s.get("duration") or 0) * fps))
    return int(s["width"]), int(s["height"]), fps, n


def safe_id(video):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "", video.stem)[:30] or "clip"
    return f"{stem}_{hashlib.md5(str(video).encode('utf-8')).hexdigest()[:6]}"


def read_exact(f, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = f.readinto(mv[got:])
        if not k:
            return None
        got += k
    return buf


_VS = {}


def vsync_args(ffmpeg):
    """Keep every source frame (no dup/drop). New ffmpeg: -fps_mode, old ffmpeg: -vsync 0."""
    if ffmpeg not in _VS:
        ok = subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "nullsrc=s=16x16:d=0.1",
                             "-fps_mode", "passthrough", "-f", "null", "-"], capture_output=True).returncode == 0
        _VS[ffmpeg] = ["-fps_mode", "passthrough"] if ok else ["-vsync", "0"]
    return _VS[ffmpeg]


def read_frames(ffmpeg, video, a, b, W, H):
    """فریم‌های a..b به‌صورت RGBA (آلفای straight) از طریق ffmpeg."""
    cmd = [ffmpeg, "-v", "error", "-i", str(video), "-an", *vsync_args(ffmpeg),
           "-vf", f"select='between(n,{a},{b})'",
           "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
    err = tempfile.TemporaryFile()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, bufsize=W * H * 4)
    try:
        for fi in range(a, b + 1):
            buf = read_exact(p.stdout, W * H * 4)
            if buf is None:
                if fi == a:
                    err.seek(0)
                    print("ffmpeg error:", err.read().decode("utf-8", "replace")[-600:].strip() or "(no message)", flush=True)
                return
            yield fi, np.frombuffer(buf, np.uint8).reshape(H, W, 4)
    finally:
        p.kill()
        p.wait()
        err.close()


def get_shots(video, args, count):
    if args.start is not None and args.end is not None:
        return [(args.shot or 1, args.start, args.end)]
    rp = video.with_name(video.stem + "_scan") / "shots_report.csv"
    if rp.exists():
        rows = [(int(r["shot"]), int(r["start_frame"]), int(r["end_frame"]))
                for r in csv.DictReader(open(rp, encoding="utf-8-sig"))]
        if args.shot is not None:
            rows = [r for r in rows if r[0] == args.shot]
            if not rows:
                sys.exit(f"Shot {args.shot} is not in {rp}.")
            return rows
        if args.all:
            return rows
        sys.exit("Give --shot N or --all.")
    if args.shot is not None or args.all:
        sys.exit("shots_report.csv not found. Use --start and --end, or give no shot arguments for the whole footage.")
    return [(1, 0, count - 1)]


# ---------------------------------------------------------------- خواندن شات (کوچک‌شده)
def load_small(ffmpeg, video, a, b, W, H, sw, sh, thr):
    bins, previews = [], []
    for fi, fr in read_frames(ffmpeg, video, a, b, W, H):
        s = cv2.resize(fr, (sw, sh), interpolation=cv2.INTER_AREA)
        al = s[..., 3]
        bins.append(al > thr)
        rgb = (s[..., :3].astype(np.uint16) * al[..., None] // 255).astype(np.uint8)
        previews.append(cv2.imencode(".png", rgb[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes())
    return bins, previews


# ---------------------------------------------------------------- انتخاب با ماوس
def pick_boxes(previews, a, sw, sh):
    import tkinter as tk
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    root.title("Draw a box around the subject")
    scr_w, scr_h = root.winfo_screenwidth(), root.winfo_screenheight()
    scale = min(1.6, (scr_w - 80) / sw, (scr_h - 260) / sh)
    cw, ch = int(sw * scale), int(sh * scale)
    st = {"photo": None, "start": None, "rect": None, "pending": None, "idx": 0, "res": [], "ids": []}
    canvas = tk.Canvas(root, width=cw, height=ch, cursor="cross", highlightthickness=0, bg="black")
    canvas.pack()
    img_id = canvas.create_image(0, 0, anchor="nw")
    info = tk.StringVar(value="Draw a box around the subject on a clean frame. Enter = add.")
    tk.Label(root, textvariable=info, font=("Segoe UI", 11)).pack(pady=2)

    def show(i):
        st["idx"] = int(float(i))
        img = cv2.imdecode(np.frombuffer(previews[st["idx"]], np.uint8), cv2.IMREAD_COLOR)
        img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        st["photo"] = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", img)[1].tobytes()))
        canvas.itemconfigure(img_id, image=st["photo"])
        canvas.tag_lower(img_id)

    def press(e):
        st["start"] = (e.x, e.y)
        if st["rect"]:
            canvas.delete(st["rect"])
        st["rect"] = canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=2)
        st["pending"] = None

    def drag(e):
        if st["start"]:
            canvas.coords(st["rect"], st["start"][0], st["start"][1], e.x, e.y)

    def release(e):
        if not st["start"]:
            return
        x0, x1 = sorted((st["start"][0], e.x))
        y0, y1 = sorted((st["start"][1], e.y))
        st["start"] = None
        if x1 - x0 > 8 and y1 - y0 > 8:
            st["pending"] = (st["idx"], [int(x0 / scale), int(y0 / scale), int((x1 - x0) / scale), int((y1 - y0) / scale)])
        else:
            canvas.delete(st["rect"])
            st["rect"] = None

    def add(_=None):
        if st["pending"]:
            st["res"].append(st["pending"])
            canvas.itemconfigure(st["rect"], outline="lime")
            st["ids"].append(st["rect"])
            st["rect"], st["pending"] = None, None
            info.set(f"{len(st['res'])} subject(s) selected. (Esc = finish)")

    def undo(_=None):
        if st["pending"] and st["rect"]:
            canvas.delete(st["rect"])
            st["rect"], st["pending"] = None, None
        elif st["res"]:
            st["res"].pop()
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
    tk.Scale(root, from_=0, to=len(previews) - 1, orient="horizontal", length=cw, command=show,
             label=f"Frame (shot starts at {a})").pack()
    bar = tk.Frame(root)
    bar.pack(pady=4)
    tk.Button(bar, text="Add (Enter)", command=add).pack(side="left", padx=6)
    tk.Button(bar, text="Undo (Backspace)", command=undo).pack(side="left", padx=6)
    tk.Button(bar, text="Done (Esc)", command=done).pack(side="left", padx=6)
    show(len(previews) // 2)
    root.mainloop()
    return [(a + i, box) for i, box in st["res"]]  # (global frame number, box in small scale)


# ---------------------------------------------------------------- ردگیری ماسک
def static_frac(bins):
    """برای هر پیکسل: کسری از فریم‌ها که آلفا داره."""
    acc = np.zeros(bins[0].shape, np.int32)
    for bn in bins:
        acc += bn
    return acc / float(len(bins))


def static_bg_mask(frac, thr, boxes):
    """پس‌زمینه‌ی ثابت = پیکسل‌های همیشه‌روشن، بیرون از کادرهای کاربر (جعبه‌ها و تخته).
    داخل کادر فقط خط‌های افقیِ کم‌ضخامت (تخته‌ی زیر پا) حذف می‌شن، نه خودِ سوژه."""
    H, W = frac.shape
    pers = (frac >= thr).astype(np.uint8)
    zone = np.zeros((H, W), np.uint8)
    for x, y, w, h in boxes:
        zone[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2] = 1
    outside = cv2.dilate(pers * (1 - zone), np.ones((3, 3), np.uint8))
    thick = cv2.morphologyEx(pers, cv2.MORPH_OPEN, np.ones((11, 1), np.uint8))
    inside = pers * zone * (1 - thick)
    return (outside > 0) | (inside > 0)


def ell(k):
    k = max(1, int(k)) | 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def make_seed(b, box, kc):
    x, y, w, h = box
    seed = np.zeros_like(b, np.uint8)
    seed[y:y + h, x:x + w] = b[y:y + h, x:x + w]
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, kc)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(seed, connectivity=8)
    if n <= 1:
        return None
    big = stats[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.05 * big]
    return np.isin(lab, keep)


def step(b, prev, kc, k_small, k_wide, seed_area):
    closed = cv2.morphologyEx(b.astype(np.uint8), cv2.MORPH_CLOSE, kc)
    n, lab = cv2.connectedComponents(closed, connectivity=8)
    pa = int(prev.sum())
    pu = prev.astype(np.uint8)
    z_small = cv2.dilate(pu, k_small) > 0
    z_wide = cv2.dilate(pu, k_wide) > 0

    def pick(zone):
        cnt = np.bincount(lab[zone & (lab > 0)], minlength=n)
        return [i for i in range(1, n) if cnt[i] >= 15]

    ids = pick(z_small) or pick(z_wide)
    if not ids:
        return prev.copy(), "NONE"
    m = np.isin(lab, ids)
    flag = ""
    area = int(m.sum())
    if pa and area > 1.5 * pa:
        m &= z_wide
        flag = "LEAK"
    elif pa and area < 0.5 * pa:
        flag = "SMALL"
    if area > 2.5 * seed_area:
        flag = flag or "BIG"
    return m, flag


def track(bins, seed_idx, seed_mask, margin):
    kc = ell(max(3, margin // 2))
    k_small, k_wide = ell(2 * 4 + 1), ell(2 * margin + 1)
    n = len(bins)
    masks = [None] * n
    flags = {}
    masks[seed_idx] = seed_mask
    seed_area = max(1, int(seed_mask.sum()))
    for d in (1, -1):
        prev = seed_mask
        i = seed_idx + d
        while 0 <= i < n:
            m, fl = step(bins[i], prev, kc, k_small, k_wide, seed_area)
            masks[i] = m
            if fl:
                flags[i] = fl
            prev = m
            i += d
    return masks, flags


# ---------------------------------------------------------------- خروجی
def crop_box(masks, sw, sh, W, H, pad):
    xs0, ys0, xs1, ys1 = sw, sh, 0, 0
    for m in masks:
        ys, xs = np.where(m)
        if len(xs):
            xs0, xs1 = min(xs0, xs.min()), max(xs1, xs.max())
            ys0, ys1 = min(ys0, ys.min()), max(ys1, ys.max())
    if xs1 <= xs0:
        return None
    fx, fy = W / sw, H / sh
    x0 = max(0, int(xs0 * fx) - pad)
    y0 = max(0, int(ys0 * fy) - pad)
    x1 = min(W, int((xs1 + 1) * fx) + pad)
    y1 = min(H, int((ys1 + 1) * fy) + pad)
    x1 -= (x1 - x0) % 2
    y1 -= (y1 - y0) % 2
    return [x0, y0, x1 - x0, y1 - y0]


def save_check(path, previews, masks, flags, a):
    n = len(previews)
    idx = sorted(set(list(np.linspace(0, n - 1, min(8, n)).astype(int)) + list(flags)[:4]))
    tiles = []
    for i in idx:
        img = cv2.imdecode(np.frombuffer(previews[i], np.uint8), cv2.IMREAD_COLOR)
        cnts, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0), 1)
        t = cv2.resize(img, (320, int(320 * img.shape[0] / img.shape[1])))
        label = f"{a + i} {flags.get(i, '')}"
        cv2.putText(t, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255) if i in flags else (255, 255, 255), 1)
        tiles.append(t)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    imwrite(path, np.vstack(rows), ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 85])


def process(video, args, ffmpeg, work_root):
    W, H, fps, count = probe(video)
    sw = min(args.work_width, W)
    sh = int(round(H * sw / W))
    fx = W / sw

    out_root = work_root / safe_id(video)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "source.txt").write_text(str(video), encoding="utf-8")
    final_out = video.with_name(video.stem + "a" + ".mov")
    seeds_path = out_root / "seeds.json"
    seeds = json.loads(seeds_path.read_text(encoding="utf-8")) if seeds_path.exists() else {}

    for shot, a, b in get_shots(video, args, count):
        print(f"\n=== {video.name} | shot {shot}: frames {a}..{b} ===", flush=True)
        key = str(shot)
        if args.pick_only and key in seeds and not args.redo_seeds:
            print("  selection already saved")
            continue
        if key in seeds and not (args.redo_seeds or args.remask) and all(
                (out_root / f"s{shot:04d}_p{k}" / "meta.json").exists() for k in range(1, len(seeds[key]) + 1)):
            print("  already masked, skipping (use --remask to redo)")
            continue
        if args.no_gui and key not in seeds:
            print("  no saved selection for this shot, skipped (run with --pick-only first)")
            continue
        bins, previews = load_small(ffmpeg, video, a, b, W, H, sw, sh, args.thr)
        if len(bins) < b - a + 1:
            print(f"Warning: only {len(bins)} of {b - a + 1} frames could be read.")
            b = a + len(bins) - 1
        if not bins:
            continue

        key = str(shot)
        if key not in seeds or args.redo_seeds:
            picks = pick_boxes(previews, a, sw, sh)
            if not picks:
                print("No box drawn; shot skipped.")
                continue
            seeds[key] = [{"frame": f, "box": [int(v * fx) for v in box], "work_width": sw} for f, box in picks]
            seeds_path.write_text(json.dumps(seeds, indent=1), encoding="utf-8")
        if args.pick_only:
            continue

        kc = ell(max(3, args.margin // 2))
        if args.bg_persist > 0 and len(bins) >= 30:
            frac = static_frac(bins)
            bg = static_bg_mask(frac, args.bg_persist, [[int(round(v / fx)) for v in sd["box"]] for sd in seeds[key]])
            ok = True
            for sd in seeds[key]:
                bx = [int(round(v / fx)) for v in sd["box"]]
                ix = min(max(sd["frame"] - a, 0), len(bins) - 1)
                raw = make_seed(bins[ix], bx, kc)
                cl = make_seed(bins[ix] & ~bg, bx, kc)
                if raw is not None and (cl is None or cl.sum() < 0.8 * raw.sum()):
                    ok = False
            if ok:
                for i in range(len(bins)):
                    bins[i] &= ~bg
                print(f"  static background removed ({100.0 * bg.mean():.1f}% of the picture)", flush=True)
                cv2.imwrite(str(out_root / f"s{shot:04d}_bg.png"), bg.astype(np.uint8) * 255)
            else:
                print("  static background NOT removed: too much of the subject would be lost", flush=True)
        if args.box_pad > 0:
            zone = np.zeros(bins[0].shape, bool)
            p = args.box_pad
            for sd in seeds[key]:
                bx, by, bw, bh = [int(round(v / fx)) for v in sd["box"]]
                zone[max(0, by - p):by + bh + p, max(0, bx - p):bx + bw + p] = True
            for i in range(len(bins)):
                bins[i] &= zone
            print(f"  tracking limited to your box + {p}px margin ({100.0 * zone.mean():.0f}% of the picture)", flush=True)
        subjects = []
        for k, sd in enumerate(seeds[key], 1):
            box = [int(round(v / fx)) for v in sd["box"]]
            idx = min(max(sd["frame"] - a, 0), len(bins) - 1)
            seed = make_seed(bins[idx], box, kc)
            if seed is None:
                print(f"Subject {k}: no alpha inside the box (frame {sd['frame']}). Use --redo-seeds to pick again.")
                continue
            masks, flags = track(bins, idx, seed, args.margin)
            cb = crop_box(masks, sw, sh, W, H, args.pad)
            if cb is None:
                print(f"Subject {k}: mask became empty.")
                continue
            subjects.append({"k": k, "masks": masks, "flags": flags, "crop": cb})
            pdir = out_root / f"s{shot:04d}_p{k}"
            (pdir / "rgba").mkdir(parents=True, exist_ok=True)
            save_check(pdir / "check.jpg", previews, masks, flags, a)
        if not subjects:
            continue

        kfull = ell(2 * int(np.ceil(fx)) + 1)
        for fi, fr in read_frames(ffmpeg, video, a, b, W, H):
            for pu in subjects:
                x, y, w, h = pu["crop"]
                up = cv2.resize(pu["masks"][fi - a].astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR)
                up = cv2.dilate((up[y:y + h, x:x + w] > 100).astype(np.uint8), kfull) > 0
                crop = fr[y:y + h, x:x + w]
                out = np.empty_like(crop)
                out[...] = crop
                out[..., 3] = np.where(up, crop[..., 3], 0)
                pdir = out_root / f"s{shot:04d}_p{pu['k']}"
                imwrite(pdir / "rgba" / f"f{fi:06d}.png", out[..., [2, 1, 0, 3]], ".png",
                        [cv2.IMWRITE_PNG_COMPRESSION, 3])

        for pu in subjects:
            pdir = out_root / f"s{shot:04d}_p{pu['k']}"
            fl = {a + i: v for i, v in sorted(pu["flags"].items())}
            (pdir / "meta.json").write_text(json.dumps({
                "video": str(video), "final_out": str(final_out), "shot": shot, "subject": pu["k"],
                "start_frame": a, "end_frame": b, "fps": fps, "width": W, "height": H,
                "crop": pu["crop"], "flags": fl,
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"Subject {pu['k']}: crop {pu['crop']} | {len(fl)} suspicious frames")
            if fl:
                print("  suspicious:", dict(list(fl.items())[:15]))
            print(f"  output: {pdir}")
            print(f"  check this picture: {pdir / 'check.jpg'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="one .mov file or a folder (all .mov inside)")
    ap.add_argument("--shot", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--start", type=int)
    ap.add_argument("--end", type=int)
    ap.add_argument("--work", default=None, help="work folder (default: <script folder>/work)")
    ap.add_argument("--pick-only", action="store_true", help="only save the boxes")
    ap.add_argument("--redo-seeds", action="store_true", help="ask for the boxes again")
    ap.add_argument("--work-width", type=int, default=800, help="tracking width")
    ap.add_argument("--thr", type=int, default=10, help="alpha threshold (0-255)")
    ap.add_argument("--margin", type=int, default=14, help="max movement between frames (small-scale px)")
    ap.add_argument("--pad", type=int, default=40, help="crop margin around the subject (real px)")
    ap.add_argument("--bg-persist", type=float, default=0.98, help="pixels with alpha in at least this fraction of frames, outside your boxes, are static background (0 = off)")
    ap.add_argument("--box-pad", type=int, default=60, help="the subject can only be tracked inside your box grown by this margin (small-scale px, 0 = off)")
    ap.add_argument("--no-gui", action="store_true", help="never open the picker; shots without saved boxes are skipped (unattended runs)")
    ap.add_argument("--remask", action="store_true", help="redo masking even if the output already exists")
    args = ap.parse_args()

    ffmpeg = find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    target = Path(args.video).resolve()
    work_root = Path(args.work).resolve() if args.work else Path(__file__).resolve().parent / "work"
    if target.is_dir():
        movs = [p for p in target.iterdir() if p.suffix.lower() == ".mov" and p.is_file()]
        # خروجی‌های قبلی (اسم + a) که اصلی‌شون کنارشون هست، دوباره پردازش نشن
        videos = sorted(p for p in movs if not (p.stem.endswith("a") and p.with_name(p.stem[:-1] + p.suffix) in movs))
        if not videos:
            sys.exit(f"No .mov file found in {target}.")
        print(f"{len(videos)} footage file(s) in the folder:")
        for v in videos:
            print("  ", v.name)
    elif target.is_file():
        videos = [target]
    else:
        sys.exit(f"Not found: {target}")
    for v in videos:
        process(v, args, ffmpeg, work_root)


if __name__ == "__main__":
    main()
