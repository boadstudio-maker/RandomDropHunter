#!/usr/bin/env python3
'Scan an edited video for cuts and regions with held frames. Write a shot plan, report and previews.'
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

GW, GH = 16, 9  # شبکه‌ی بلوک‌ها
LW, LH = 480, 270  # رزولوشن تحلیل


def tc(frame, fps):
    f = int(round(fps))
    s, ff = divmod(int(frame), f)
    m, ss = divmod(s, 60)
    h, mm = divmod(m, 60)
    return f"{h:02d}:{mm:02d}:{ss:02d}:{ff:02d}"


def read_diffs(cap, first, count, W, H):
    'Compute per-block differences from the previous frame.'
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    tiles, prev = [], None
    for i in range(count):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (LW, LH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
        if prev is None:
            tiles.append(np.zeros((GH, GW), np.float32))
        else:
            d = np.abs(g - prev)
            tiles.append(d.reshape(GH, LH // GH, GW, LW // GW).mean(axis=(1, 3)))
        prev = g
        if (i + 1) % 3000 == 0:
            print(f'  Read {i + 1}/{count} frames', flush=True)
    return np.array(tiles)


def find_cuts(T, cut_mean, cut_ratio):
    'Locate cuts relative to surrounding motion.'
    mean = T.mean(axis=(1, 2))
    cuts = []
    for i in range(1, len(T)):
        if mean[i] < cut_mean:
            continue
        lo, hi = max(1, i - 6), min(len(T), i + 7)
        nb = [mean[j] for j in range(lo, hi) if j != i and mean[j] > 0.3]
        ref = float(np.median(nb)) if nb else 0.0
        if mean[i] > cut_ratio * max(ref, 1.0):
            cuts.append(i)
    return cuts


def stutter_stats(series, thr, max_short):
    held = series < thr
    n = len(held)
    runs, i = [], 0
    while i < n:
        if held[i]:
            j = i
            while j < n and held[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_short:
                runs.append(j - i)
            i = j
        else:
            i += 1
    return (sum(runs) / n if n else 0.0), len(runs), (float(np.mean(runs)) if runs else 0.0)


def components(mask):
    'Group adjacent flagged blocks using eight-way connectivity.'
    seen = np.zeros_like(mask, bool)
    out = []
    for r in range(mask.shape[0]):
        for c in range(mask.shape[1]):
            if mask[r, c] and not seen[r, c]:
                stack, comp = [(r, c)], []
                seen[r, c] = True
                while stack:
                    y, x = stack.pop()
                    comp.append((y, x))
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1] and mask[ny, nx] and not seen[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                out.append(comp)
    return out


def rects_touch(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def analyse_shot(S, args):
    'Analyze block differences within one shot.'
    frac = np.zeros((GH, GW))
    nruns = np.zeros((GH, GW))
    mrun = np.zeros((GH, GW))
    active = np.zeros((GH, GW), bool)
    for r in range(GH):
        for c in range(GW):
            frac[r, c], nruns[r, c], mrun[r, c] = stutter_stats(S[:, r, c], args.thr, args.max_short)
            held_all = (S[:, r, c] < args.thr).mean()
            active[r, c] = S[:, r, c].mean() > 0.4 and held_all < 0.25  # حرکت سالم (pulldown هم حساب می‌شه)
    moving = S.mean(axis=0) > 0.5  # هر بلوکی که توی شات حرکت داره
    strong = (frac >= args.min_frac) & (nruns >= args.min_runs) & (mrun >= 1.8)
    # بلوک‌های ضعیف‌تر (دست، شاخ، دامن...) فقط وقتی حساب می‌شن که به بلوک قوی چسبیده باشن
    weak = strong | ((frac >= args.weak_frac) & (nruns >= 2) & (mrun >= 1.5))

    items = []
    for comp in components(weak):
        if sum(bool(strong[p]) for p in comp) < args.min_tiles:
            continue
        ys = [p[0] for p in comp]
        xs = [p[1] for p in comp]
        mg = args.margin
        rect = (max(0, min(xs) - mg), max(0, min(ys) - mg), min(GW - 1, max(xs) + mg), min(GH - 1, max(ys) + mg))
        items.append({"rect": rect, "tiles": set(comp)})
    # کادرهایی که به هم می‌خورن یا هم‌پوشانی دارن یکی بشن (مثلاً یک سوژه که دو تکه شده)
    merged = True
    while merged and len(items) > 1:
        merged = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if rects_touch(items[i]["rect"], items[j]["rect"]):
                    a, b = items[i]["rect"], items[j]["rect"]
                    items[i] = {"rect": (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])),
                                "tiles": items[i]["tiles"] | items[j]["tiles"]}
                    del items[j]
                    merged = True
                    break
            if merged:
                break

    boxes = []
    for it in items:
        x0, y0, x1, y1 = it["rect"]
        comp = it["tiles"]
        inside = [(r, c) for r in range(y0, y1 + 1) for c in range(x0, x1 + 1) if (r, c) not in comp]
        overlap = float(np.mean([active[r, c] for r, c in inside])) if inside else 0.0
        # حرکتِ بلافاصله بیرونِ کادر = احتمالاً کادر وسط یک سوژه بریده شده
        ring = [(r, c) for r in range(max(0, y0 - 1), min(GH - 1, y1 + 1) + 1)
                for c in range(max(0, x0 - 1), min(GW - 1, x1 + 1) + 1)
                if not (x0 <= c <= x1 and y0 <= r <= y1)]
        edge = float(np.mean([moving[r, c] for r, c in ring])) if ring else 0.0
        strong_t = [p for p in comp if strong[p]]
        boxes.append({
            "tiles": (x0, y0, x1, y1),
            "stutter_pct": float(np.mean([frac[p] for p in strong_t]) * 100),
            "overlap_pct": overlap * 100,
            "edge_pct": edge * 100,
        })
    return boxes, frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0, help='Start time in seconds')
    ap.add_argument("--duration", type=float, default=None, help='Duration to scan in seconds')
    ap.add_argument("--thr", type=float, default=0.15, help='Difference threshold for a held frame')
    ap.add_argument("--max-short", type=int, default=9, help='Maximum short hold length used to distinguish stutter from a pause')
    ap.add_argument("--min-frac", type=float, default=0.35, help='Minimum fraction of stuttering frames per block')
    ap.add_argument("--min-runs", type=int, default=4)
    ap.add_argument("--min-tiles", type=int, default=2, help='Minimum strong blocks per region')
    ap.add_argument("--weak-frac", type=float, default=0.4,
                    help='Minimum hold fraction for weak blocks bordering strong blocks')
    ap.add_argument("--edge-limit", type=float, default=25.0,
                    help='Outer motion threshold for classifying a region as COMPLEX')
    ap.add_argument("--overlap", type=float, default=12.0, help='Healthy motion threshold inside a COMPLEX region')
    ap.add_argument("--heatmap", action="store_true",
                    help='Write per-shot heatmaps showing the hold fraction per block')
    ap.add_argument("--margin", type=int, default=1,
                    help='Region margin in blocks (0 is tight, default 1)')
    ap.add_argument("--min-shot", type=int, default=24, help='Skip shots shorter than this frame count')
    ap.add_argument("--cut-mean", type=float, default=10.0, help='Minimum difference for a cut')
    ap.add_argument("--cut-ratio", type=float, default=3.0, help='Minimum cut difference relative to surrounding frames')
    args = ap.parse_args()

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit('Could not open video.')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    first = int(args.start * fps)
    count = total - first if args.duration is None else min(total - first, int(args.duration * fps))
    print(f'{video.name}: {W}x{H}, {fps:.2f} fps, scanning {count} frames from frame {first}')

    T = read_diffs(cap, first, count, W, H)
    cuts = find_cuts(T, args.cut_mean, args.cut_ratio)
    bounds = [0] + cuts + [len(T)]
    print(f'{len(cuts) + 1} shots found.')

    out = video.with_name(video.stem + "_scan")
    # عکس‌های اسکن‌های قبلی پاک بشن تا با شماره‌ی شات‌های جدید قاطی نشن
    for sub in ("preview", "heatmap"):
        shutil.rmtree(out / sub, ignore_errors=True)
    (out / "preview").mkdir(parents=True, exist_ok=True)
    rows, plan = [], []
    for si, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
        n = b - a
        fa, fb = first + a, first + b - 1
        row = {"shot": si, "start_tc": tc(fa, fps), "end_tc": tc(fb, fps), "start_frame": fa,
               "end_frame": fb, "frames": n, "class": "OK", "boxes": "", "stutter_pct": "", "overlap_pct": "", "box_classes": "", "edge_pct": ""}
        if n < args.min_shot:
            row["class"] = "SHORT"
            rows.append(row)
            continue
        boxes, fracmap = analyse_shot(T[a + 1:b], args)
        if args.heatmap:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fa + n // 2)
            okh, himg = cap.read()
            if okh:
                tw_, th_ = W / GW, H / GH
                over = himg.copy()
                for r_ in range(GH):
                    for c_ in range(GW):
                        v = float(fracmap[r_, c_])
                        if v >= 0.15:
                            p0 = (int(c_ * tw_), int(r_ * th_))
                            p1 = (int((c_ + 1) * tw_), int((r_ + 1) * th_))
                            cv2.rectangle(over, p0, p1, (0, 0, int(255 * min(1, v * 1.3))), -1)
                            cv2.putText(himg, f"{v * 100:.0f}", (p0[0] + 8, p0[1] + 40),
                                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
                himg = cv2.addWeighted(over, 0.4, himg, 0.6, 0)
                (out / "heatmap").mkdir(exist_ok=True)
                cv2.imwrite(str(out / "heatmap" / f"shot_{si:04d}.jpg"), himg, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if boxes:
            tw, th = W / GW, H / GH
            real, cls = [], "ISOLATED"
            for bx in boxes:
                x0, y0, x1, y1 = bx["tiles"]
                x, y = int(x0 * tw), int(y0 * th)
                w, h = int((x1 + 1) * tw) - x, int((y1 + 1) * th) - y
                w -= w % 2
                h -= h % 2
                bx["box"] = (x, y, w, h)
                bx["cls"] = "COMPLEX" if (bx["overlap_pct"] > args.overlap or bx["edge_pct"] > args.edge_limit) else "ISOLATED"
                real.append(bx)
                if bx["cls"] == "COMPLEX":
                    cls = "COMPLEX"
            row["class"] = cls
            row["boxes"] = " | ".join(f"{b_['box'][0]},{b_['box'][1]},{b_['box'][2]},{b_['box'][3]}" for b_ in real)
            row["stutter_pct"] = " | ".join(f"{b_['stutter_pct']:.0f}" for b_ in real)
            row["overlap_pct"] = " | ".join(f"{b_['overlap_pct']:.0f}" for b_ in real)
            row["box_classes"] = " | ".join(b_["cls"] for b_ in real)
            row["edge_pct"] = " | ".join(f"{b_['edge_pct']:.0f}" for b_ in real)
            # عکس پیش‌نمایش از وسط شات
            cap.set(cv2.CAP_PROP_POS_FRAMES, fa + n // 2)
            ok, img = cap.read()
            if ok:
                for b_ in real:
                    x, y, w, h = b_["box"]
                    col = (0, 200, 0) if b_["cls"] == "ISOLATED" else (0, 0, 255)
                    cv2.rectangle(img, (x, y), (x + w, y + h), col, 6)
                cv2.putText(img, f"shot {si} {row['start_tc']} {cls}", (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
                cv2.imwrite(str(out / "preview" / f"shot_{si:04d}_{cls}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            plan.append({"shot": si, "start_frame": fa, "end_frame": fb, "class": cls,
                         "boxes": [list(map(int, b_["box"])) for b_ in real],
                         "box_classes": [b_["cls"] for b_ in real]})
        rows.append(row)
    cap.release()

    with open(out / "shots_report.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "shots_plan.json").write_text(json.dumps({"video": str(video), "fps": fps, "shots": plan},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")

    # ورقه‌ی مرور: چند پیش‌نمایش توی یک عکس (۴×۳)، تا لازم نباشه عکس‌ها رو یکی‌یکی باز کنی
    pics = sorted((out / "preview").glob("shot_*.jpg"))
    for k in range(0, len(pics), 12):
        tiles = []
        for pth in pics[k:k + 12]:
            im = cv2.imread(str(pth))
            if im is not None:
                tiles.append(cv2.resize(im, (640, 360)))
        while len(tiles) < 12:
            tiles.append(np.zeros((360, 640, 3), np.uint8))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 12, 4)])
        cv2.imwrite(str(out / f"review_{k // 12 + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cnt = {}
    for r in rows:
        cnt[r["class"]] = cnt.get(r["class"], 0) + 1
    print('Summary:', ", ".join(f"{k}: {v}" for k, v in sorted(cnt.items())))
    print(f"Report: {out / 'shots_report.csv'}")
    print(f"Previews: {out / 'preview'}")
    if pics:
        print(f'Contact sheets (up to 12 shots each): {out}\\review_01.jpg ...')


if __name__ == "__main__":
    main()
