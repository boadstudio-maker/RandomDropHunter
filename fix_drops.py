#!/usr/bin/env python3
"""
fix_drops.py - tool 4: repair random frame drops (held frames) in ordinary footage.

Works on the whole frame. It uses the events found by scan_drops.py: for every possible_hold, the held frames
are rebuilt by RIFE in ComfyUI from the last real frame before the hold and the first real frame after it.
The whole video is re-encoded to H.264 (<name>_fixed.mp4), source audio copied. Constant frame rate assumed.

  python fix_drops.py shot.mp4 --dry-run                          scan and list what would be repaired
  python fix_drops.py shot.mp4 --engine blend                     test the pipeline without ComfyUI
  python fix_drops.py shot.mp4                                    real run (ComfyUI must be running)
  python fix_drops.py shot.mp4 --report frame_drops.csv           reuse a CSV from scan_drops.py

Finished events are skipped on re-run. --redo rebuilds everything.
timestamp_gap events are listed but not repaired: they have no repeated picture to rebuild.
"""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from alpha_fix import GraphError, match_sharpness, patch_workflow, run_prompt, upload_file  # noqa: E402
from alpha_mask import find_exe, imwrite  # noqa: E402
import scan_drops  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass


def load_events(args, video):
    """List of (kind, first_frame, last_frame), frames counted from 1 as in the scan report."""
    if args.report:
        rows = []
        with open(args.report, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                p = Path(r["file"])
                try:
                    same = p.resolve() == video
                except OSError:
                    same = False
                if same or p.name == video.name:
                    rows.append(r)
        if not rows:
            sys.exit(f"{video.name} is not in {args.report}. Run scan_drops.py on it first.")
        return [(r["event"], int(r["first_frame"]), int(r["last_frame"])) for r in rows
                if r["event"] in ("possible_hold", "timestamp_gap")]
    print("No --report given: scanning the video first ...", flush=True)
    try:
        return [(k, first, last) for k, first, last, _s, _d in scan_drops.scan(video)]
    except (cv2.error, ValueError, OSError) as exc:
        sys.exit(f"Scan failed: {exc}")


def make_plan(events, total, max_gap):
    """possible_hold frames first..last (1-based) are copies of the frame before them.
    Real frames: a = first-2 and b = last (0-based). Rebuilt frames: first-1 .. last-1 (0-based)."""
    jobs, skipped = [], []
    for kind, first, last in events:
        if kind != "possible_hold":
            skipped.append((first, "timestamp_gap: no repeated picture to rebuild"))
            continue
        n = last - first + 1
        a, b = first - 2, last
        if n > max_gap:
            skipped.append((first, f"hold of {n} frames is longer than --max-gap {max_gap} (probably intentional)"))
        elif a < 0 or b >= total:
            skipped.append((first, "no real frame on one side of the hold"))
        else:
            jobs.append({"id": f"{first:08d}", "n": n, "a": a, "b": b, "first": first, "last": last})
    return jobs, skipped


def grab_frames(video, indices, folder):
    """One sequential pass (seeking is unreliable in long-GOP files). Saves each wanted frame as PNG."""
    cap = cv2.VideoCapture(str(video))
    want, last = set(indices), max(indices)
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(last + 1):
        ok, f = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(f"Could not decode frame {i + 1}.")
        if i in want:
            imwrite(folder / f"{i:08d}.png", f, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 1])
    cap.release()


def interp_blend(a, b, n):
    A, B = a.astype(np.float32), b.astype(np.float32)
    return [np.clip(A * (1 - m / (n + 1)) + B * (m / (n + 1)), 0, 255).astype(np.uint8) for m in range(1, n + 1)]


def interp_comfy(args, base, wf, a, b, n, job_dir, tag):
    """RIFE with multiplier n+1 on a two-frame video gives frames at t = 0, 1/(n+1), ... 1."""
    mult = n + 1
    kdir = job_dir / "keys"
    shutil.rmtree(kdir, ignore_errors=True)
    kdir.mkdir(parents=True)
    for i, img in enumerate((a, b)):
        imwrite(kdir / f"{i:05d}.png", img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 1])
    ffmpeg = find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    mp4 = job_dir / "keys.mp4"
    codec = (["-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv444p"] if args.yuv444
             else ["-c:v", "libx264rgb", "-crf", "0", "-pix_fmt", "rgb24"])
    r = subprocess.run([ffmpeg, "-y", "-v", "error", "-framerate", "10", "-i", str(kdir / "%05d.png"),
                        *codec, "-preset", "veryfast", str(mp4)], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("ffmpeg could not build the key-frame video:\n" + r.stderr[-600:])
    name = f"dh_{tag}_{hashlib.md5(mp4.read_bytes()).hexdigest()[:10]}.mp4"
    if args.comfy_input:
        shutil.copy(mp4, Path(args.comfy_input) / name)
    else:
        upload_file(base, mp4, name)
    wf2, found = patch_workflow(wf, name, mult, f"dropfix/{tag}", args.model_name)
    if not found["load"] or not found["save"]:
        raise GraphError(f"No Load Video or Save Image node in the graph. load={found['load']} save={found['save']}")
    blobs = run_prompt(base, wf2, set(map(str, found["save"])), args.timeout)
    if len(blobs) != mult + 1:
        raise RuntimeError(f"ComfyUI returned {len(blobs)} images but {mult + 1} are needed "
                           f"(multiplier={mult}, and only one Save Image node may be active).")
    outs = [cv2.imdecode(np.frombuffer(x, np.uint8), cv2.IMREAD_COLOR) for x in blobs]
    return outs[1:n + 1]


def repair_job(args, base, wf, job, work, size):
    job_dir = work / "jobs" / job["id"]
    done = job_dir / "done.json"
    if done.exists() and not args.redo:
        return json.loads(done.read_text(encoding="utf-8")), "cached"
    job_dir.mkdir(parents=True, exist_ok=True)
    a = cv2.imdecode(np.frombuffer((work / "src" / f"{job['a']:08d}.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    b = cv2.imdecode(np.frombuffer((work / "src" / f"{job['b']:08d}.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    n = job["n"]
    outs = interp_blend(a, b, n) if args.engine == "blend" else interp_comfy(args, base, wf, a, b, n, job_dir, job["id"])
    patches = []
    for m, img in enumerate(outs, 1):
        if img.shape[1::-1] != size:
            img = cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)
        if not args.no_sharpen and args.engine != "blend":
            img = match_sharpness(img, a, b, strength=args.sharpen_strength)
        frame = job["a"] + m
        path = job_dir / f"{frame:08d}.png"
        imwrite(path, img, ".png", [cv2.IMWRITE_PNG_COMPRESSION, 1])
        patches.append({"frame": frame, "png": str(path)})
    done.write_text(json.dumps(patches), encoding="utf-8")
    return patches, "ok"


def assemble(args, video, patches, out_path):
    by_frame = {p["frame"]: p["png"] for p in patches}
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ffmpeg = find_exe("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    tmp = out_path.with_name(out_path.stem + ".part" + out_path.suffix)
    proc = subprocess.Popen([ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                             "-r", f"{fps}", "-i", "-", "-i", str(video), "-map", "0:v", "-map", "1:a?",
                             "-c:v", "libx264", "-crf", str(args.crf), "-preset", args.preset,
                             "-pix_fmt", "yuv420p", "-c:a", "copy", str(tmp)], stdin=subprocess.PIPE)
    n = 0
    for i in range(total):
        ok, f = cap.read()
        if not ok:
            break
        if i in by_frame:
            f = cv2.imdecode(np.frombuffer(Path(by_frame[i]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        proc.stdin.write(f.tobytes())
        n += 1
        if n % 2000 == 0:
            print(f"   encoding {n}/{total}", flush=True)
    proc.stdin.close()
    rc = proc.wait()
    cap.release()
    if rc:
        raise RuntimeError("ffmpeg failed while encoding the final video (see its message above).")
    tmp.replace(out_path)
    return n


def main():
    ap = argparse.ArgumentParser(description="Repair random frame holds in ordinary footage with ComfyUI RIFE.")
    ap.add_argument("video")
    ap.add_argument("--report", type=Path, default=None, help="CSV from scan_drops.py (default: scan the video now)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be repaired, change nothing")
    ap.add_argument("--engine", choices=["comfy", "blend"], default="comfy")
    ap.add_argument("--workflow", default=str(HERE / "comfy_api_1.json"))
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--comfy-input", default=None, help="if API upload fails: path of ComfyUI\\input")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--max-gap", type=int, default=8,
                    help="longest hold (in frames) that is repaired; longer ones are treated as intentional")
    ap.add_argument("--yuv444", action="store_true", help="if ComfyUI cannot read the RGB video")
    ap.add_argument("--no-sharpen", action="store_true")
    ap.add_argument("--sharpen-strength", type=float, default=0.5)
    ap.add_argument("--crf", type=int, default=14)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", default=None)
    ap.add_argument("--work", default=None)
    ap.add_argument("--redo", action="store_true", help="rebuild finished events too")
    args = ap.parse_args()

    video = Path(args.video).resolve()
    if not video.is_file():
        sys.exit(f"Not found: {video}")
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()

    events = load_events(args, video)
    jobs, skipped = make_plan(events, total, args.max_gap)
    print(f"{len(jobs)} hold(s) to repair, {len(skipped)} skipped.")
    for j in jobs:
        print(f"  frames {j['first']}-{j['last']} ({j['n']} held): rebuilt from real frames {j['a'] + 1} and {j['b'] + 1}")
    for first, why in skipped:
        print(f"  skipped at frame {first}: {why}")
    if args.dry_run or not jobs:
        return

    wf, base = None, args.server.rstrip("/")
    if args.engine == "comfy":
        wf = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
        if "prompt" in wf and isinstance(wf["prompt"], dict):
            wf = wf["prompt"]
        if "nodes" in wf and "links" in wf:
            sys.exit("This is a normal Save file, not an API file. In ComfyUI use Workflow > Export (API).")
        try:
            urllib.request.urlopen(base + "/queue", timeout=10).read()
        except Exception as exc:  # noqa: BLE001
            sys.exit(f"ComfyUI is not reachable at {base}: {exc}\nStart it, or use --engine blend for a pipeline test.")

    work = Path(args.work) if args.work else video.with_name(video.stem + "_dropfix")
    out_path = Path(args.out) if args.out else video.with_name(video.stem + "_fixed.mp4")
    todo = [j for j in jobs if args.redo or not (work / "jobs" / j["id"] / "done.json").exists()]
    if todo:
        print("Reading the real frames ...", flush=True)
        grab_frames(video, sorted({x for j in todo for x in (j["a"], j["b"])}), work / "src")

    patches, failed = [], []
    t0 = time.time()
    for i, job in enumerate(jobs, 1):
        try:
            got, state = repair_job(args, base, wf, job, work, size)
            patches += got
            print(f"[{i}/{len(jobs)}] frames {job['first']}-{job['last']}: {state}", flush=True)
        except GraphError as exc:
            sys.exit(f"ComfyUI graph problem: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed.append((job, str(exc)))
            print(f"[{i}/{len(jobs)}] frames {job['first']}-{job['last']}: FAILED: {exc}", flush=True)
    if not patches:
        sys.exit("Nothing was rebuilt, so no video was written.")
    frames = assemble(args, video, patches, out_path)
    print(f"\nDone in {time.time() - t0:.0f} s: {len(patches)} frames rebuilt, {len(failed)} event(s) failed, "
          f"{frames} frames written to {out_path}")
    if failed:
        print("Failed events keep their original held frames. Run again to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    main()
