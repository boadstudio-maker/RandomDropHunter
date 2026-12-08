#!/usr/bin/env python3
"""
alpha_fix.py - steps 2-4: find held (duplicate) subject frames, interpolate with ComfyUI (RIFE),
build "<name>a.mov" (ProRes 4444 + alpha) next to the original footage.

The final file contains ONLY the subject (people/equipment removed). Use --keep-people for the old behaviour.

  python alpha_fix.py "<work or s0001_p1 folder>" --dry-run        report + drops.jpg only
  python alpha_fix.py "<...>" --engine blend                        test without ComfyUI
  python alpha_fix.py "<...>" --workflow comfy_api_1.json           real run
Finished work is skipped on re-run. --redo = rebuild everything, --recompose = rebuild only the final .mov.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from math import gcd
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alpha_mask import find_exe, imwrite, probe, read_frames  # noqa: E402


# ------------------------------------------------------------------ ابزار کوچک
def imread(path):
    """BGRA (یا BGR) از مسیر، امن برای مسیر فارسی."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)


def premul(bgra):
    a = bgra[..., 3:4].astype(np.float32) / 255.0
    return bgra[..., :3].astype(np.float32) * a


def lap_var(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def match_sharpness(new, ca, cb, max_amount=2.5, strength=0.5):
    """RIFE نرم می‌سازه؛ شارپی رو به سطح فریم‌های واقعی دو طرف می‌رسونیم (همون منطق batch_fix)."""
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


def detect_keyframes(d, ratio, min_abs, win, min_gap):
    n = len(d)
    keys = [0]
    for i in range(1, n):
        lo, hi = max(1, i - win), min(n, i + win + 1)
        base = np.percentile(d[lo:hi], 30)
        if d[i] > max(ratio * base, min_abs) and i - keys[-1] >= min_gap:
            keys.append(i)
    return keys


# ------------------------------------------------------------------ تشخیص
def compute_diffs(pdir, a, b):
    """d[i] = میانگین تغییر سوژه نسبت به فریم قبل (فقط روی پیکسل‌هایی که سوژه اونجا بوده)."""
    n = b - a + 1
    d = np.zeros(n)
    prev_g = prev_m = None
    for i in range(n):
        p = pdir / "rgba" / f"f{a + i:06d}.png"
        img = imread(p)
        if img is None or img.ndim != 3 or img.shape[2] != 4:
            sys.exit(f"Could not read {p} or it has no alpha. Run alpha_mask.py again.")
        img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(cv2.cvtColor(np.clip(premul(img), 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY),
                             (5, 5), 0).astype(np.float32)
        m = img[..., 3] > 10
        if prev_g is not None:
            u = m | prev_m
            if u.sum() >= 50:
                d[i] = float(np.abs(g - prev_g)[u].mean())
        prev_g, prev_m = g, m
    return d


def get_diffs(pdir, meta, args):
    a, b = meta["start_frame"], meta["end_frame"]
    cache = pdir / "diffs.npy"
    if cache.exists() and not args.rescan and cache.stat().st_mtime > (pdir / "meta.json").stat().st_mtime:
        d = np.load(cache)
        if len(d) == b - a + 1:
            return d
    print("  computing frame differences ...", flush=True)
    d = compute_diffs(pdir, a, b)
    np.save(cache, d)
    return d


def make_plan(d, args):
    keys = detect_keyframes(d, args.ratio, args.min_abs, 6, 2)
    pairs, skipped = [], []
    for p, (a, b) in enumerate(zip(keys[:-1], keys[1:])):
        gap = b - a
        if gap < 2:
            continue
        if gap > args.max_gap:
            skipped.append((a, b, f"gap {gap} > max-gap"))
        elif d[a + 1:b + 1].max() > args.cut:
            skipped.append((a, b, "jump/cut"))
        else:
            pairs.append(p)
    return keys, pairs, skipped


def draw_plot(path, d, keys, pairs):
    n = len(d)
    W, H = max(900, min(2400, n * 3)), 300
    img = np.full((H, W, 3), 255, np.uint8)
    vmax = max(1.0, float(np.percentile(d, 99)) * 1.2)
    bw = W / n
    kset = set(keys)
    inter = set()
    for p in pairs:
        inter.update(range(keys[p] + 1, keys[p + 1]))
    for i in range(n):
        h = int(min(1.0, d[i] / vmax) * (H - 30))
        x0, x1 = int(i * bw), max(int(i * bw) + 1, int((i + 1) * bw) - 1)
        col = (60, 160, 60) if i in kset else (170, 170, 170)
        cv2.rectangle(img, (x0, H - 20 - h), (x1, H - 20), col, -1)
        if i in inter:
            cv2.rectangle(img, (x0, H - 14), (x1, H - 6), (0, 120, 255), -1)
    cv2.putText(img, f"green = key frame | orange = will be interpolated | frames={n} keys={len(keys)}",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    imwrite(path, img, ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 90])


def report(pdir, meta, d, keys, pairs, skipped):
    n = len(d)
    held = int((d[1:] < 0.15).sum())
    gaps = np.diff(keys).tolist()
    fill = sum(keys[p + 1] - keys[p] - 1 for p in pairs)
    print(f"  frames: {n} | held (duplicates): {held} | key frames: {len(keys)} | "
          f"pairs to interpolate: {len(pairs)} | new frames: {fill}")
    if gaps:
        print(f"  gap between key frames: min {min(gaps)}, max {max(gaps)}, mean {np.mean(gaps):.1f}")
    for a, b, why in skipped[:10]:
        print(f"  skipped: frames {meta['start_frame'] + a}..{meta['start_frame'] + b} ({why})")
    if keys and keys[-1] < n - 1:
        print(f"  the last {n - 1 - keys[-1]} frame(s) come after the last key frame and are not interpolated.")
    if held < 0.05 * n:
        print("  note: almost no held frames. This shot may have no drop problem, or lower --min-abs.")
    draw_plot(pdir / "drops.jpg", d, keys, pairs)
    print(f"  plot: {pdir / 'drops.jpg'}")


# ------------------------------------------------------------------ ComfyUI
class GraphError(Exception):
    pass


def _retry(fn, tries=4):
    for t in range(tries):
        try:
            return fn()
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def http_json(url, data=None, timeout=60):
    def go():
        req = urllib.request.Request(url, data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    return _retry(go)


def http_bytes(url, timeout=300):
    def go():
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()
    return _retry(go)


def upload_file(base, path, name):
    bd = uuid.uuid4().hex
    body = b"".join([
        f'--{bd}\r\nContent-Disposition: form-data; name="type"\r\n\r\ninput\r\n'.encode(),
        f'--{bd}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
        (f'--{bd}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
         f'Content-Type: application/octet-stream\r\n\r\n').encode(),
        Path(path).read_bytes(), b"\r\n", f"--{bd}--\r\n".encode(),
    ])
    req = urllib.request.Request(base + "/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={bd}"})

    def go():
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    return _retry(go)


def patch_workflow(wf, video_name, mult, prefix, model_name):
    wf = json.loads(json.dumps(wf))
    found = {"load": [], "mult": [], "save": [], "removed": []}
    vid_ext = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif")
    for nid, node in list(wf.items()):
        if not isinstance(node, dict):
            continue
        ct, inp = node.get("class_type", ""), node.get("inputs", {})
        low = ct.lower().replace("_", "").replace(" ", "")
        is_load = "loadvideo" in low or "videoload" in low
        if not is_load:
            for k in ("file", "video"):
                v = inp.get(k)
                if isinstance(v, str) and v.lower().endswith(vid_ext):
                    is_load = True
        if is_load:
            inp["file" if "file" in inp else "video"] = video_name
            found["load"].append(f"{nid}:{ct}")
        if "multiplier" in inp and not isinstance(inp["multiplier"], list):
            inp["multiplier"] = mult
            found["mult"].append(nid)
        if model_name and "model_name" in inp and not isinstance(inp["model_name"], list):
            inp["model_name"] = model_name
        if "saveimage" in low or "previewimage" in low:
            if "filename_prefix" in inp:
                inp["filename_prefix"] = prefix
            found["save"].append(nid)
        elif any(s in low for s in ("savevideo", "videocombine", "saveanimated")):
            del wf[nid]
            found["removed"].append(nid)
    for nid, node in list(wf.items()):
        if not isinstance(node, dict) or "frameinterpolate" not in node.get("class_type", "").lower():
            continue
        m = node.get("inputs", {}).get("multiplier")
        if isinstance(m, list):
            src = wf.get(str(m[0]))
            if src and "value" in src.get("inputs", {}):
                src["inputs"]["value"] = mult
                found["mult"].append(str(m[0]))
    if not found["save"]:
        for nid, node in list(wf.items()):
            if isinstance(node, dict) and node.get("class_type") == "FrameInterpolate":
                wf["pf_save"] = {"class_type": "SaveImage",
                                 "inputs": {"images": [nid, 0], "filename_prefix": prefix}}
                found["save"].append("pf_save")
                break
    return wf, found


def run_prompt(base, wf, save_ids, timeout):
    pid = http_json(base + "/prompt", {"prompt": wf, "client_id": uuid.uuid4().hex})["prompt_id"]
    t0 = time.time()
    while True:
        hist = http_json(f"{base}/history/{pid}")
        if pid in hist:
            h = hist[pid]
            if (h.get("status") or {}).get("status_str") == "error":
                raise RuntimeError("ComfyUI error: " + json.dumps(h.get("status"), ensure_ascii=False)[:600])
            if h.get("outputs"):
                break
        if time.time() - t0 > timeout:
            raise TimeoutError("ComfyUI did not answer in time.")
        time.sleep(2)
    imgs = []
    for nid, out in h["outputs"].items():
        if str(nid) in save_ids or not save_ids:
            imgs += out.get("images", [])
    imgs.sort(key=lambda i: (i.get("subfolder", ""), i["filename"]))
    blobs = []
    for i in imgs:
        q = urllib.parse.urlencode({"filename": i["filename"], "subfolder": i.get("subfolder", ""),
                                    "type": i.get("type", "output")})
        blobs.append(http_bytes(f"{base}/view?{q}"))
    return blobs


# ------------------------------------------------------------------ میان‌یابی
def side_by_side(bgra):
    """رنگ (ضرب‌شده در آلفا، روی مشکی) و آلفا (خاکستری) کنار هم؛ یک بار RIFE برای هر دو."""
    a = bgra[..., 3]
    return np.hstack([np.clip(premul(bgra) + 0.5, 0, 255).astype(np.uint8), cv2.merge([a, a, a])])


def split_side(img, w):
    """برعکس side_by_side. خروجی BGRA (آلفای straight) + نسخه‌ی premult رنگ برای شارپ."""
    pm = img[:, :w].astype(np.float32)
    al = img[:, w:2 * w].astype(np.float32).mean(axis=2) / 255.0
    al[al < 0.02] = 0
    col = np.where(al[..., None] > 0, pm / np.maximum(al[..., None], 1e-3), 0)
    out = np.dstack([np.clip(col, 0, 255), al * 255]).astype(np.uint8)
    return out, img[:, :w]


def interp_blend(crops, mult):
    """بدون ComfyUI: ترکیب خطی ساده. فقط برای تست مسیر."""
    outs = []
    for i in range(len(crops) - 1):
        A, B = side_by_side(crops[i]).astype(np.float32), side_by_side(crops[i + 1]).astype(np.float32)
        for k in range(mult):
            outs.append(np.clip(A * (1 - k / mult) + B * (k / mult), 0, 255).astype(np.uint8))
    outs.append(side_by_side(crops[-1]))
    return outs


def interp_comfy(args, base, wf, crops, tmp, tag, mult):
    ffmpeg = find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    kdir = tmp / "keys"
    shutil.rmtree(kdir, ignore_errors=True)
    kdir.mkdir(parents=True)
    for i, c in enumerate(crops):
        imwrite(kdir / f"{i:05d}.png", side_by_side(c), ".png", [cv2.IMWRITE_PNG_COMPRESSION, 1])
    mp4 = tmp / "keys.mp4"
    codec = (["-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p"] if args.yuv444
             else ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"])
    r = subprocess.run([ffmpeg, "-y", "-v", "error", "-framerate", "10", "-i", str(kdir / "%05d.png"),
                        *codec, "-preset", "veryfast", str(mp4)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("ffmpeg could not build the key-frame video:\n" + r.stderr[-600:])
    name = f"pf_{tag}_{hashlib.md5(mp4.read_bytes()).hexdigest()[:10]}.mp4"
    if args.comfy_input:
        shutil.copy(mp4, Path(args.comfy_input) / name)
    else:
        upload_file(base, mp4, name)
    wf2, found = patch_workflow(wf, name, mult, f"alphafix/{tag}", args.model_name)
    if not found["load"] or not found["save"]:
        raise GraphError(f"No Load Video or Save Image node in the graph. load={found['load']} save={found['save']}")
    blobs = run_prompt(base, wf2, set(map(str, found["save"])), args.timeout)
    need = (len(crops) - 1) * mult + 1
    if len(blobs) != need:
        raise RuntimeError(f"ComfyUI returned {len(blobs)} images but {need} are needed "
                           f"(multiplier={mult}, and only one Save Image node may be active).")
    return [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in blobs]


def lcm(a, b):
    return a * b // gcd(a, b)


def union_bbox(crops, pad):
    """کادر تنگ دور ناحیه‌ی تغییرکرده بین کلیدی‌های این بخش. قسمت‌های ثابتِ آلفا (مثل جعبه‌های خاکستری) میان‌یابی نمی‌شن."""
    H, W = crops[0].shape[:2]
    m = np.zeros((H, W), bool)
    for i in range(len(crops) - 1):
        d = cv2.absdiff(crops[i], crops[i + 1]).max(axis=2).astype(np.float32)
        m |= cv2.GaussianBlur(d, (0, 0), 2) > 6
    if not m.any():
        for c in crops:
            m |= c[..., 3] > 0
    ys, xs = np.where(m)
    if len(xs) == 0:
        return 0, 0, W - W % 2, H - H % 2
    x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)
    y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + 1 + pad)
    x1 -= (x1 - x0) % 2
    y1 -= (y1 - y0) % 2
    return int(x0), int(y0), int(x1), int(y1)


def plan_chunks(pairs, keys, args):
    """تقسیم بهینه‌ی جفت‌ها به بخش‌ها: کمترین تعداد فریمِ ساخته‌شده توسط RIFE (هزینه‌ی ثابت هر بخش هم حساب می‌شه)."""
    if args.mult > 0:
        chunks, cur = [], []
        for p in pairs:
            if cur and (p != cur[-1] + 1 or len(cur) >= args.chunk):
                chunks.append((cur, args.mult))
                cur = []
            cur.append(p)
        if cur:
            chunks.append((cur, args.mult))
        return chunks
    runs, cur = [], []
    for p in pairs:
        if cur and p != cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        runs.append(cur)
    chunks = []
    for r in runs:
        n = len(r)
        best = [0.0] + [float("inf")] * n
        back = [0] * (n + 1)
        mults = {}
        for i in range(1, n + 1):
            m = 1
            for j in range(i - 1, max(-1, i - 1 - args.chunk), -1):
                g = keys[r[j] + 1] - keys[r[j]]
                m = lcm(m, g)
                if m > args.max_mult and j != i - 1:
                    break
                cost = best[j] + args.fixed_cost + (i - j) * (m - 1)
                if cost < best[i]:
                    best[i], back[i] = cost, j
                    mults[(j, i)] = m
        i = n
        seg = []
        while i > 0:
            j = back[i]
            seg.append((r[j:i], mults[(j, i)]))
            i = j
        chunks.extend(reversed(seg))
    return chunks


def fix_subject(pdir, meta, keys, pairs, args, base, wf):
    a0 = meta["start_frame"]
    cw, chh = meta["crop"][2], meta["crop"][3]
    fdir = pdir / "fixed"
    if args.redo:
        shutil.rmtree(fdir, ignore_errors=True)
    fdir.mkdir(exist_ok=True)

    def targets(p):
        return [a0 + keys[p] + m for m in range(1, keys[p + 1] - keys[p])]

    chunks = plan_chunks(pairs, keys, args)
    print(f"  plan: {len(chunks)} parts, ~{sum(len(ch) * (m - 1) for ch, m in chunks)} RIFE frames "
          f"for {sum(len(targets(p)) for ch, _ in chunks for p in ch)} needed", flush=True)

    made = 0
    t_start = time.time()
    done_new = 0
    total_new = sum(len(targets(p)) for ch, _ in chunks for p in ch)
    for ci, (ch, mult) in enumerate(chunks, 1):
        need = [f for p in ch for f in targets(p)]
        if all((fdir / f"f{f:06d}.png").exists() for f in need):
            made += len(need)
            continue
        t0 = time.time()
        ks = [keys[ch[0]]] + [keys[p + 1] for p in ch]
        full = [imread(pdir / "rgba" / f"f{a0 + k:06d}.png") for k in ks]
        x0, y0, x1, y1 = union_bbox(full, args.pad)
        crops = [c[y0:y1, x0:x1].copy() for c in full]
        w = x1 - x0
        print(f"  part {ci}/{len(chunks)}: {len(ch)} pairs, {len(need)} new frames, multiplier {mult}, "
              f"size {w}x{y1 - y0}", flush=True)
        if args.engine == "blend":
            outs = interp_blend(crops, mult)
        else:
            tag = f"{pdir.parent.name}_{pdir.name}_{ci}".replace(" ", "_")
            outs = interp_comfy(args, base, wf, crops, pdir / "tmp", tag, mult)
        for j, p in enumerate(ch):
            ca, cb = premul(crops[j]), premul(crops[j + 1])
            gap = keys[p + 1] - keys[p]
            for m in range(1, gap):
                k = min(max(int(round(m / gap * mult)), 1), mult - 1)
                img = outs[j * mult + k]
                if img.shape[1] != 2 * w:
                    img = cv2.resize(img, (2 * w, img.shape[0]))
                bgra, pm = split_side(img, w)
                if not args.no_sharpen and args.engine != "blend":
                    sharp = match_sharpness(pm, np.clip(ca, 0, 255).astype(np.uint8),
                                            np.clip(cb, 0, 255).astype(np.uint8), strength=args.sharpen_strength)
                    al = bgra[..., 3:4].astype(np.float32) / 255
                    col = np.where(al > 0, sharp.astype(np.float32) / np.maximum(al, 1e-3), 0)
                    bgra[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
                canvas = full[j].copy()  # بیرون از کادر، تصویر ثابتِ کلیدی
                canvas[y0:y1, x0:x1] = bgra
                fi = a0 + keys[p] + m
                imwrite(fdir / f"f{fi:06d}.png", canvas, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 3])
                made += 1
        shutil.rmtree(pdir / "tmp", ignore_errors=True)
        done_new += len(need)
        el = time.time() - t_start
        eta = el / done_new * (total_new - done_new) if done_new else 0
        print(f"    this part {time.time() - t0:.0f}s | total {done_new}/{total_new} | ETA ~ {eta / 60:.1f} min",
              flush=True)
    return made


# ------------------------------------------------------------------ ساخت فایل نهایی
def probe_color(video):
    ffprobe = find_exe("ffprobe.exe" if sys.platform.startswith("win") else "ffprobe")
    r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=color_space,color_primaries,color_transfer", "-of", "json", str(video)],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        s = json.loads(r.stdout)["streams"][0]
    except Exception:
        return {}
    return {k: v for k, v in s.items() if v and v != "unknown"}


def read_png_rgba(path):
    img = imread(path)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    return img[..., [2, 1, 0, 3]]


def subject_only_frame(fi, W, H, subjects):
    """Transparent full frame containing only the subject(s): the fixed frame if it exists, else the masked original."""
    canvas = np.zeros((H, W, 4), np.uint8)
    for pdir, meta in subjects:
        if not (meta["start_frame"] <= fi <= meta["end_frame"]):
            continue
        fp = pdir / "fixed" / f"f{fi:06d}.png"
        rgba = read_png_rgba(fp if fp.exists() else pdir / "rgba" / f"f{fi:06d}.png")
        if rgba is None:
            continue
        x, y, w, h = meta["crop"]
        h, w = min(h, rgba.shape[0], H - y), min(w, rgba.shape[1], W - x)
        rgba = rgba[:h, :w]
        reg = canvas[y:y + h, x:x + w]
        if not reg[..., 3].any():
            reg[...] = rgba
        else:  # second subject overlapping the first: straight-alpha "over"
            na = rgba[..., 3:4].astype(np.float32) / 255
            ra = reg[..., 3:4].astype(np.float32) / 255
            oa = na + ra * (1 - na)
            oc = (rgba[..., :3] * na + reg[..., :3] * ra * (1 - na)) / np.maximum(oa, 1e-4)
            reg[...] = np.dstack([np.clip(oc, 0, 255), np.clip(oa * 255, 0, 255)]).astype(np.uint8)
    return canvas


def compose(video, final_out, subjects, args):
    """subjects: list of (pdir, meta). Default: subject-only output. --keep-people: old behaviour."""
    ffmpeg = find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    W, H, fps, count = probe(video)
    keep = args.keep_people
    patch = {}
    for pdir, meta in subjects:
        for f in (pdir / "fixed").glob("f*.png"):
            patch.setdefault(int(f.stem[1:]), []).append((pdir, meta["crop"], f))
    if keep and not patch:
        print(f"{video.name}: no frames to replace; final file not built.")
        return False
    if Path(final_out).resolve() == Path(video).resolve():
        sys.exit("Output path equals the source footage; stopped.")
    covered = np.zeros(count, bool)
    if not keep:
        for _, m in subjects:
            covered[m["start_frame"]:m["end_frame"] + 1] = True
        if not covered.all():
            print(f"  note: {int((~covered).sum())} frame(s) are outside the processed shots and keep the original picture.")
    need_video = keep or not covered.all()
    col = probe_color(video)
    mat = {"bt709": "bt709", "smpte170m": "smpte170m", "bt470bg": "bt470bg", "bt2020nc": "bt2020nc"}.get(
        col.get("color_space", ""))
    vf = (f"scale=out_color_matrix={'bt601' if mat in ('smpte170m', 'bt470bg') else mat}:out_range=tv,"
          if mat else "") + "format=yuva444p10le"
    tags = []
    for k, flag in (("color_space", "-colorspace"), ("color_primaries", "-color_primaries"),
                    ("color_transfer", "-color_trc")):
        if col.get(k):
            tags += [flag, col[k]]
    tmp_out = Path(final_out).with_suffix(".part.mov")
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
           "-r", f"{fps:.6f}", "-i", "-", "-i", str(video), "-map", "0:v", "-map", "1:a?",
           "-vf", vf, "-c:v", "prores_ks", "-profile:v", "4444", "-alpha_bits", "16", "-vendor", "apl0",
           *tags, "-c:a", "copy", str(tmp_out)]
    print(f"\nBuilding {Path(final_out).name}: {W}x{H} | {count} frames | "
          f"{'keep people' if keep else 'subject only'} | {len(patch)} interpolated frames", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    kdil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    src = read_frames(ffmpeg, video, 0, count - 1, W, H) if need_video else ((i, None) for i in range(count))
    written = 0
    try:
        for fi, fr in src:
            if keep:
                if fi in patch:
                    fr = fr.copy()
                    for pdir, (x, y, w, h), newp in patch[fi]:
                        old = imread(pdir / "rgba" / f"f{fi:06d}.png")[..., 3] > 0
                        old = cv2.dilate(old.astype(np.uint8), kdil) > 0
                        new = imread(newp)  # BGRA
                        na = new[..., 3:4].astype(np.float32) / 255
                        nc = new[..., [2, 1, 0]].astype(np.float32)
                        reg = fr[y:y + h, x:x + w].astype(np.float32)
                        ra = reg[..., 3:4] / 255
                        ra = np.where(old[..., None], 0, ra)
                        oa = na + ra * (1 - na)
                        oc = (nc * na + reg[..., :3] * ra * (1 - na)) / np.maximum(oa, 1e-4)
                        fr[y:y + h, x:x + w] = np.dstack([np.clip(oc, 0, 255), np.clip(oa * 255, 0, 255)]).astype(np.uint8)
            elif covered[fi]:
                fr = subject_only_frame(fi, W, H, subjects)
            proc.stdin.write(fr.tobytes())
            written += 1
            if written % 200 == 0:
                print(f"   {written}/{count}", flush=True)
        proc.stdin.close()
        proc.wait()
    except BrokenPipeError:
        proc.wait()
    if proc.returncode or written == 0:
        tmp_out.unlink(missing_ok=True)
        sys.exit("ffmpeg did not build the final file.")
    if written < count:
        print(f"Warning: only {written} of {count} frames were read.")
    Path(final_out).unlink(missing_ok=True)
    tmp_out.rename(final_out)
    print(f"Done: {final_out}  ({Path(final_out).stat().st_size / 1024 / 1024:.0f} MB)")
    return True


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="one subject folder (has meta.json) or a folder above it, e.g. edit02\\work")
    ap.add_argument("--dry-run", action="store_true", help="report and drops.jpg only")
    ap.add_argument("--engine", choices=["comfy", "blend"], default="comfy")
    ap.add_argument("--workflow", default=None, help="default: comfy_api_1.json next to the script")
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input", default=None, help="if API upload fails: path of ComfyUI\\input")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--mult", type=int, default=0, help="0 = automatic (smallest needed multiplier)")
    ap.add_argument("--max-mult", type=int, default=12)
    ap.add_argument("--pad", type=int, default=48, help="margin around the subject for interpolation")
    ap.add_argument("--fixed-cost", type=float, default=1.5, help="fixed cost of one ComfyUI run, in units of one RIFE frame (used for planning parts)")
    ap.add_argument("--chunk", type=int, default=6, help="key pairs per ComfyUI run (RAM)")
    ap.add_argument("--ratio", type=float, default=2.2)
    ap.add_argument("--min-abs", type=float, default=0.5)
    ap.add_argument("--max-gap", type=int, default=12)
    ap.add_argument("--cut", type=float, default=100.0, help="change above this between two key frames = hard cut, not interpolated")
    ap.add_argument("--no-sharpen", action="store_true")
    ap.add_argument("--sharpen-strength", type=float, default=0.5)
    ap.add_argument("--yuv444", action="store_true", help="if ComfyUI cannot read the RGB video")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--rescan", action="store_true", help="recompute frame differences")
    ap.add_argument("--redo", action="store_true", help="delete generated frames and rebuild everything")
    ap.add_argument("--no-compose", action="store_true", help="do not build the final .mov")
    ap.add_argument("--keep-people", action="store_true", help="old behaviour: keep the whole original picture (people included), only replace the subject")
    ap.add_argument("--recompose", action="store_true", help="rebuild the final .mov from existing frames even if already built")
    args = ap.parse_args()

    root = Path(args.path)
    pdirs = sorted({p.parent for p in root.rglob("meta.json") if (p.parent / "rgba").is_dir()})
    if not pdirs:
        sys.exit(f"No subject folder (with meta.json and rgba) in {root}. Run alpha_mask.py first.")

    base, wf = None, None
    if not args.dry_run and args.engine == "comfy":
        wpath = Path(args.workflow) if args.workflow else next(
            (p for p in (Path(__file__).resolve().parent / n for n in ("comfy_api_1.json", "comfy_api.json"))
             if p.exists()), None)
        if not wpath or not wpath.exists():
            sys.exit("ComfyUI graph file not found. Give --workflow comfy_api_1.json.")
        wf = json.loads(wpath.read_text(encoding="utf-8"))
        if "prompt" in wf and isinstance(wf["prompt"], dict):
            wf = wf["prompt"]
        if "nodes" in wf and "links" in wf:
            sys.exit("This is a normal Save file, not API format. In ComfyUI use Workflow > Export (API).")
        base = args.server.rstrip("/")
        try:
            http_json(base + "/queue", timeout=10)
        except Exception as e:  # noqa: BLE001
            sys.exit(f"Cannot connect to ComfyUI ({base}): {e}")

    mode = "keep-people" if args.keep_people else "subject-only"
    skip, told = set(), set()
    for pdir in pdirs:
        meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
        mk = pdir.parent / "composed.json"
        if args.dry_run or args.redo or args.recompose or not mk.exists() or not Path(meta["final_out"]).exists():
            continue
        try:
            if json.loads(mk.read_text(encoding="utf-8")).get("mode") == mode:
                skip.add(meta["video"])
        except Exception:  # noqa: BLE001
            pass

    failed, bad = [], set()
    for pdir in pdirs:
        meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
        if meta["video"] in skip:
            if meta["video"] not in told:
                told.add(meta["video"])
                print(f"\n=== {Path(meta['video']).name}: already done, skipped (--recompose or --redo to rebuild) ===")
            continue
        print(f"\n=== {pdir.parent.name} / {pdir.name}  ({Path(meta['video']).name}, shot {meta['shot']}) ===")
        try:
            d = get_diffs(pdir, meta, args)
            keys, pairs, skipped = make_plan(d, args)
            report(pdir, meta, d, keys, pairs, skipped)
            if args.dry_run:
                continue
            if not pairs:
                print("  nothing to interpolate.")
                continue
            n = fix_subject(pdir, meta, keys, pairs, args, base, wf)
            print(f"  {n} new frames ready.")
        except GraphError as e:
            print(f"\nGRAPH PROBLEM (not a shot problem):\n{e}", file=sys.stderr)
            sys.exit(3)
        except Exception as e:  # noqa: BLE001
            bad.add(meta["video"])
            failed.append((pdir.name, str(e)))
            print(f"  ERROR: {e}")

    if args.dry_run:
        return
    if failed:
        print("\nThese subjects failed (their footage is not composed):")
        for n, e in failed:
            print(f"  {n}: {e[:300]}")
    if not args.no_compose:
        groups = {}
        for pdir in pdirs:
            meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
            if meta["video"] in skip or meta["video"] in bad:
                continue
            groups.setdefault((meta["video"], meta["final_out"]), []).append((pdir, meta))
        for (video, final_out), subjects in groups.items():
            if compose(Path(video), final_out, subjects, args):
                (subjects[0][0].parent / "composed.json").write_text(json.dumps(
                    {"mode": mode, "final": str(final_out), "time": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
