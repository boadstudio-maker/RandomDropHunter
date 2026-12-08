#!/usr/bin/env python3
'Repair selected shot regions through the ComfyUI API and assemble the edited film.'
import argparse
import json
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fix_region as fr  # noqa: E402


# ---------------------------------------------------------------- ComfyUI API
def _retry(fn, tries=6):
    for i in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError:
            raise
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def http_json(url, obj=None, timeout=60):
    data = None if obj is None else json.dumps(obj).encode("utf-8")

    def go():
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    return _retry(go)


def http_bytes(url, timeout=120):
    def go():
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()
    return _retry(go)


def upload_file(base, path, name):
    b = uuid.uuid4().hex
    body = b"".join([
        f'--{b}\r\nContent-Disposition: form-data; name="type"\r\n\r\ninput\r\n'.encode(),
        f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n'.encode(),
        (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\n'
         f'Content-Type: application/octet-stream\r\n\r\n').encode(),
        Path(path).read_bytes(), b"\r\n", f"--{b}--\r\n".encode(),
    ])
    req = urllib.request.Request(base + "/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    def go():
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    return _retry(go)


class GraphError(Exception):
    pass


def patch_workflow(wf, video_name, mult, prefix, model_name):
    wf = json.loads(json.dumps(wf))
    found = {"load": [], "mult": [], "save": [], "removed": [], "model": []}
    vid_ext = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".gif")
    for nid, node in list(wf.items()):
        if not isinstance(node, dict):
            continue
        ct, inp = node.get("class_type", ""), node.get("inputs", {})
        low = ct.lower().replace("_", "").replace(" ", "")
        # نود بارگذاری ویدیو: از روی اسم یا از روی ورودیِ فایل ویدیویی
        is_load = "loadvideo" in low or "videoload" in low
        if not is_load:
            for k in ("file", "video"):
                v = inp.get(k)
                if isinstance(v, str) and v.lower().endswith(vid_ext):
                    is_load = True
        if is_load:
            key = "file" if "file" in inp else "video"
            inp[key] = video_name
            found["load"].append(f"{nid}:{ct}")
        if "multiplier" in inp and not isinstance(inp["multiplier"], list):
            inp["multiplier"] = mult
            found["mult"].append(f"{nid}:{ct}")
        if "model_name" in inp and not isinstance(inp["model_name"], list):
            if model_name:
                inp["model_name"] = model_name
            found["model"].append(str(inp["model_name"]))
        if "saveimage" in low or "previewimage" in low:
            if "filename_prefix" in inp:
                inp["filename_prefix"] = prefix
            found["save"].append(nid)
        elif any(s_ in low for s_ in ("savevideo", "videocombine", "saveanimated")):
            del wf[nid]
            found["removed"].append(f"{nid}:{ct}")
    # ضریب: اگه multiplier به یه نود عدد (PrimitiveInt) وصله، همون نود رو تنظیم کن
    for nid, node in list(wf.items()):
        if not isinstance(node, dict) or "frameinterpolate" not in node.get("class_type", "").lower():
            continue
        m = node.get("inputs", {}).get("multiplier")
        if isinstance(m, list):
            src = wf.get(str(m[0]))
            if src and "value" in src.get("inputs", {}):
                src["inputs"]["value"] = mult
                found["mult"].append(f"{m[0]}:{src.get('class_type')}")
    # اگه نود Save Image توی JSON نبود، خودم یکی به خروجی تداخل فریم وصل می‌کنم
    if not found["save"]:
        for nid, node in list(wf.items()):
            ct = node.get("class_type", "") if isinstance(node, dict) else ""
            if ct == "FrameInterpolate":
                wf["bf_save"] = {"class_type": "SaveImage",
                                 "inputs": {"images": [nid, 0], "filename_prefix": prefix}}
                found["save"].append("bf_save")
                break
    return wf, found


def describe_graph(wf):
    lines = []
    for nid, node in wf.items():
        if isinstance(node, dict):
            inp = {k: v for k, v in node.get("inputs", {}).items() if not isinstance(v, list)}
            lines.append(f"   Node {nid}: {node.get('class_type')}  {json.dumps(inp, ensure_ascii=False)[:150]}")
    return "\n".join(lines)


def run_prompt(base, wf, save_ids, timeout):
    res = http_json(base + "/prompt", {"prompt": wf, "client_id": uuid.uuid4().hex})
    pid = res["prompt_id"]
    t0 = time.time()
    while True:
        hist = http_json(f"{base}/history/{pid}")
        if pid in hist:
            h = hist[pid]
            st = (h.get("status") or {}).get("status_str")
            if st == "error":
                raise RuntimeError('ComfyUI error: ' + json.dumps(h.get("status"), ensure_ascii=False)[:600])
            if h.get("outputs"):
                break
        if time.time() - t0 > timeout:
            raise TimeoutError('ComfyUI timed out.')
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


# ---------------------------------------------------------------- helpers
def region_diffs_crop(frames_gray):
    d = np.zeros(len(frames_gray))
    for i in range(1, len(frames_gray)):
        d[i] = np.abs(frames_gray[i] - frames_gray[i - 1]).mean()
    return d


def read_shot_diffs(cap, fa, fb, box):
    x0, y0, x1, y1 = box
    cap.set(cv2.CAP_PROP_POS_FRAMES, fa)
    grays = []
    for _ in range(fa, fb + 1):
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        grays.append(cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32))
    return region_diffs_crop(grays)


def process_job(args, cap, base, wf, shot, bi, box, jobdir, log):
    fa, fb = shot["start_frame"], shot["end_frame"]
    jobdir.mkdir(parents=True, exist_ok=True)
    d = read_shot_diffs(cap, fa, fb, box)
    keys = fr.detect_keyframes(d, args.ratio, args.min_abs, 6, 2)
    pairs = []
    for p, (a, b) in enumerate(zip(keys[:-1], keys[1:])):
        gap = b - a
        if 2 <= gap <= args.max_gap and d[a + 1:b + 1].max() <= args.cut:
            pairs.append(p)
    if len(keys) < 3 or not pairs:
        log('   Skipped: too few keyframes.')
        return []
    # ذخیره‌ی کراپ فریم‌های کلیدی
    x0, y0, x1, y1 = box
    kdir = jobdir / "keys"
    shutil.rmtree(kdir, ignore_errors=True)
    kdir.mkdir()
    want = {fa + k: n for n, k in enumerate(keys)}
    cap.set(cv2.CAP_PROP_POS_FRAMES, fa)
    for fi in range(fa, fb + 1):
        ok, f = cap.read()
        if not ok:
            break
        if fi in want:
            cv2.imwrite(str(kdir / f"{want[fi]:05d}.png"), f[y0:y1, x0:x1])
    ffmpeg = fr.find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    keys_mp4 = jobdir / "keys.mp4"
    fr.run([ffmpeg, "-y", "-framerate", "10", "-i", str(kdir / "%05d.png"), "-c:v", "libx264", "-crf", "0",
            "-preset", "veryfast", "-pix_fmt", "yuv444p", str(keys_mp4)])
    name = f"bf_{jobdir.name}.mp4"
    if args.comfy_input:
        shutil.copy(keys_mp4, Path(args.comfy_input) / name)
    else:
        upload_file(base, keys_mp4, name)
    wf2, found = patch_workflow(wf, name, args.mult, f"batchfix/{jobdir.name}", args.model_name)
    if not found["load"] or not found["save"]:
        raise GraphError(f"Missing Load Video or Save Image/Preview Image node. Detected load={found['load']} save={found['save']}. Available workflow nodes: " + describe_graph(wf))
    blobs = run_prompt(base, wf2, set(map(str, found["save"])), args.timeout)
    need = (len(keys) - 1) * args.mult + 1
    if len(blobs) != need:
        raise RuntimeError(f'ComfyUI {len(blobs)} images returned, but {need} required. Set multiplier to {args.mult} and enable exactly one Save Image node.')
    outs = [cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) for b in blobs]
    pdir = jobdir / "patches"
    shutil.rmtree(pdir, ignore_errors=True)
    pdir.mkdir()
    patches = []
    for p in pairs:
        a, b = keys[p], keys[p + 1]
        ca, cb = cv2.imread(str(kdir / f"{p:05d}.png")), cv2.imread(str(kdir / f"{p + 1:05d}.png"))
        gap = b - a
        for m in range(1, gap):
            k = min(max(int(round(m / gap * args.mult)), 1), args.mult - 1)
            img = outs[p * args.mult + k]
            if img.shape[:2] != (y1 - y0, x1 - x0):
                img = cv2.resize(img, (x1 - x0, y1 - y0))
            if not args.no_sharpen:
                img = fr.match_sharpness(img, ca, cb, strength=args.sharpen_strength)
            fi = fa + a + m
            path = pdir / f"{fi:08d}.png"
            cv2.imwrite(str(path), img)
            patches.append({"frame": fi, "png": str(path), "box": [x0, y0, x1, y1]})
    (jobdir / "done.json").write_text(json.dumps(patches), encoding="utf-8")
    return patches


def assemble(args, video, all_patches, out_path, log):
    by_frame = {}
    for pt in all_patches:
        by_frame.setdefault(pt["frame"], []).append(pt)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ffmpeg = fr.find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    import subprocess
    proc = subprocess.Popen([ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}",
                             "-i", "-", "-i", str(video), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264",
                             "-crf", str(args.crf), "-preset", args.preset, "-pix_fmt", "yuv420p", "-c:a", "copy",
                             str(out_path)], stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    masks = {}
    for i in range(total):
        ok, f = cap.read()
        if not ok:
            break
        for pt in by_frame.get(i, []):
            x0, y0, x1, y1 = pt["box"]
            key = (y1 - y0, x1 - x0)
            if key not in masks:
                masks[key] = fr.feather_mask(key[0], key[1], args.feather)
            new = cv2.imread(pt["png"]).astype(np.float32)
            reg = f[y0:y1, x0:x1].astype(np.float32)
            f[y0:y1, x0:x1] = np.clip(new * masks[key] + reg * (1 - masks[key]), 0, 255).astype(np.uint8)
        proc.stdin.write(f.tobytes())
        if (i + 1) % 2000 == 0:
            log(f'   Encoding frame {i + 1}/{total}')
    proc.stdin.close()
    proc.wait()
    cap.release()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--workflow", required=True, help='ComfyUI workflow exported in API format')
    ap.add_argument("--plan", default=None, help='Default: <video>_scan/shots_plan.json')
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input", default=None,
                    help='Local ComfyUI input folder to use instead of uploading')
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--shots", default=None, help='Only process these shots, e.g. 3,5,8')
    ap.add_argument("--include-complex", action="store_true", help='Include regions classified as COMPLEX')
    ap.add_argument("--mult", type=int, default=16)
    ap.add_argument("--model-name", default=None, help='Override the workflow model name')
    ap.add_argument("--ratio", type=float, default=2.2)
    ap.add_argument("--min-abs", type=float, default=0.5)
    ap.add_argument("--max-gap", type=int, default=12)
    ap.add_argument("--cut", type=float, default=20.0)
    ap.add_argument("--feather", type=int, default=24)
    ap.add_argument("--no-sharpen", action="store_true")
    ap.add_argument("--sharpen-strength", type=float, default=0.5)
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--no-assemble", action="store_true", help='Repair regions without assembling the final video')
    args = ap.parse_args()

    video = Path(args.video).resolve()
    plan_path = Path(args.plan) if args.plan else video.with_name(video.stem + "_scan") / "shots_plan.json"
    if not plan_path.exists():
        sys.exit(f'{plan_path} not found. Run scan_shots.py first.')
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    wf = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    if "prompt" in wf and isinstance(wf["prompt"], dict):
        wf = wf["prompt"]
    if "nodes" in wf and "links" in wf:
        sys.exit('Export the workflow in API format from ComfyUI.')

    work = Path(args.work) if args.work else video.with_name(video.stem + "_batch")
    work.mkdir(exist_ok=True)
    out_path = Path(args.out) if args.out else video.with_name(video.stem + "_fixed.mp4")
    only = {int(x) for x in args.shots.split(",")} if args.shots else None

    def log(s):
        print(s, flush=True)

    # بررسی اتصال
    base = args.server.rstrip("/")
    try:
        http_json(base + "/queue", timeout=10)
    except Exception as e:  # noqa: BLE001
        sys.exit(f'Could not connect to ComfyUI ({base}): {e}. Check the server address with --server.')

    jobs = []
    for shot in plan["shots"]:
        if only and shot["shot"] not in only:
            continue
        for bi, (box, cls) in enumerate(zip(shot["boxes"], shot.get("box_classes", ["ISOLATED"] * len(shot["boxes"])))):
            if cls == "COMPLEX" and not args.include_complex:
                continue
            jobs.append((shot, bi, box))
    log(f'{len(jobs)} shot-region jobs queued.')

    cap = cv2.VideoCapture(str(video))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    all_patches, failed = [], []
    for n, (shot, bi, box) in enumerate(jobs, 1):
        jobdir = work / f"s{shot['shot']:04d}_b{bi + 1}"
        done = jobdir / "done.json"
        log(f"[{n}/{len(jobs)}] Shot {shot['shot']} region {bi + 1} ({shot['end_frame'] - shot['start_frame'] + 1} frames)")
        if done.exists():
            all_patches += json.loads(done.read_text(encoding="utf-8"))
            log('   Already completed.')
            continue
        try:
            cb = fr.clamp_box(tuple(box), W, H)
            all_patches += process_job(args, cap, base, wf, shot, bi, cb, jobdir, log)
        except GraphError as e:
            cap.release()
            sys.exit(f'Workflow error. Batch stopped: {e}')
        except Exception as e:  # noqa: BLE001
            failed.append((shot["shot"], bi + 1, str(e)))
            log(f'   Error: {e}')
    cap.release()

    if failed:
        log('Failed jobs:')
        for s, b, e in failed:
            log(f'  Shot {s} region {b}: {e[:200]}')
    if args.no_assemble:
        return
    if not all_patches:
        sys.exit('No frames were repaired. No output video was created.')
    log(f'Assembling the film with {len(all_patches)} repaired frames ...')
    total = assemble(args, video, all_patches, out_path, log)
    log(f'Finished: {out_path}  ({total} frames)')


if __name__ == "__main__":
    main()
