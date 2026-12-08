#!/usr/bin/env python3
"""
check_setup.py - checks that everything RandomDropHunter needs is installed and reachable.

  python check_setup.py                       full check
  python check_setup.py --skip-comfy          skip the ComfyUI part (scan_drops.py needs no ComfyUI)
  python check_setup.py --server http://127.0.0.1:8188

Every line starts with OK, WARN or FAIL. Fix the FAIL lines first; the hint after "->" says what to do.
"""
import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEEDED_NODES = ["LoadVideo", "GetVideoComponents", "FrameInterpolationModelLoader", "FrameInterpolate", "SaveImage"]
MODEL = "rife_v4.25.safetensors"

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass

counts = {"OK": 0, "WARN": 0, "FAIL": 0}


def say(level, text, hint=""):
    counts[level] += 1
    print(f"{level:4} {text}" + (f"\n       -> {hint}" if hint else ""))


def find_exe(name):
    win = sys.platform.startswith("win")
    for cand in ([name + ".exe", name] if win else [name]):
        local = HERE / cand
        if local.exists():
            return str(local)
        found = shutil.which(cand)
        if found:
            return found
    return None


def check_python():
    v = sys.version_info
    if v < (3, 9):
        say("FAIL", f"Python {v.major}.{v.minor} is too old", "Install Python 3.9 or newer from python.org.")
    else:
        say("OK", f"Python {v.major}.{v.minor}.{v.micro}")
    if not (HERE / ".venv").exists() and sys.prefix == sys.base_prefix:
        say("WARN", "not running inside the project's .venv",
            "Fine if the packages below are installed. Otherwise follow the setup steps in docs.")
    try:
        import tkinter  # noqa: F401
        say("OK", "Tkinter (needed for the box picker of the subject tool)")
    except Exception:  # noqa: BLE001
        say("WARN", "Tkinter is missing", "Only the subject box picker and edit_plan.py need it. Reinstall Python and keep "
            "the tcl/tk option ticked.")
    for mod, pkg in (("numpy", "numpy"), ("cv2", "opencv-python")):
        try:
            m = __import__(mod)
            say("OK", f"{pkg} {getattr(m, '__version__', '')}".strip())
        except Exception:  # noqa: BLE001
            say("FAIL", f"{pkg} is not installed", "Run: python -m pip install -r requirements.txt")


def check_ffmpeg():
    ff, fp = find_exe("ffmpeg"), find_exe("ffprobe")
    if not ff:
        say("FAIL", "ffmpeg not found", "Put ffmpeg on PATH (see docs) or copy ffmpeg.exe next to the scripts.")
        return
    say("OK", f"ffmpeg: {ff}")
    say("OK", f"ffprobe: {fp}") if fp else say("FAIL", "ffprobe not found", "It comes with ffmpeg. Put it on PATH too.")
    try:
        out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30).stdout
    except Exception as exc:  # noqa: BLE001
        say("FAIL", f"could not run ffmpeg: {exc}")
        return
    for enc, why in (("libx264", "final H.264 videos"), ("libx264rgb", "key-frame videos sent to ComfyUI"),
                     ("prores_ks", "subject output (ProRes 4444 with alpha)")):
        if f" {enc} " in out:
            say("OK", f"ffmpeg encoder {enc}")
        else:
            say("FAIL", f"ffmpeg has no {enc} encoder ({why})", "Install a full build of ffmpeg (for example the gyan.dev 'full' build).")


def get_json(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def check_comfy(server):
    base = server.rstrip("/")
    try:
        urllib.request.urlopen(base + "/queue", timeout=10).read()
    except Exception as exc:  # noqa: BLE001
        say("FAIL", f"ComfyUI is not reachable at {base} ({exc})",
            "Start ComfyUI first. If it uses another port, run again with --server http://127.0.0.1:PORT")
        return
    say("OK", f"ComfyUI answers at {base}")
    for node in NEEDED_NODES:
        try:
            info = get_json(f"{base}/object_info/{node}")
        except Exception:  # noqa: BLE001
            info = {}
        if node not in info:
            say("FAIL", f"ComfyUI has no node {node}", "Update ComfyUI to the latest version, restart it and run this again.")
            continue
        say("OK", f"node {node}")
        if node == "FrameInterpolationModelLoader":
            try:
                models = info[node]["input"]["required"]["model_name"][0]
            except Exception:  # noqa: BLE001
                models = []
            if MODEL in models:
                say("OK", f"model {MODEL}")
            else:
                shown = ", ".join(models) if models else "none listed"
                say("FAIL", f"model {MODEL} is not in the loader's list ({shown})",
                    "Download the model from https://huggingface.co/Comfy-Org/Frame-Interpolation/blob/main/frame_interpolation/rife_v4.25.safetensors, install it, restart ComfyUI and run this check again.")
    wf = HERE / "comfy_api_1.json"
    try:
        data = json.loads(wf.read_text(encoding="utf-8"))
        if "nodes" in data and "links" in data:
            say("FAIL", "comfy_api_1.json is a normal Save file, not an API file", "Use the file from the project, or Workflow > Export (API).")
        else:
            say("OK", "comfy_api_1.json is in API format")
    except Exception as exc:  # noqa: BLE001
        say("FAIL", f"cannot read comfy_api_1.json ({exc})", "Keep it next to the scripts.")


def main():
    ap = argparse.ArgumentParser(description="Check the RandomDropHunter setup.")
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--skip-comfy", action="store_true", help="do not check ComfyUI (scan_drops.py works without it)")
    a = ap.parse_args()
    print("RandomDropHunter setup check\n")
    check_python()
    check_ffmpeg()
    if a.skip_comfy:
        say("WARN", "ComfyUI check skipped", "Needed for every repair tool, not for scanning.")
    else:
        check_comfy(a.server)
    print(f"\n{counts['OK']} OK, {counts['WARN']} warning(s), {counts['FAIL']} failure(s)")
    if counts["FAIL"]:
        print("Fix the FAIL lines above and run this again.")
        sys.exit(1)
    print("Ready.")


if __name__ == "__main__":
    main()
