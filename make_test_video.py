#!/usr/bin/env python3
"""
make_test_video.py - makes a small test video with KNOWN dropped frames, so you can try the tools
without your own footage.

  python make_test_video.py            writes test_footage/drops_test.mp4
  python scan_drops.py test_footage/drops_test.mp4
  python fix_drops.py test_footage/drops_test.mp4 --dry-run

The video is 1280x720, 25 fps, 6 seconds. Two shapes move quickly across a gradient (fast enough for the scanner to notice a hold). These frames are held
(each one repeats the picture before it), counting frames from 1 like the scan report does:
  frames 41-42   (2 held)
  frames 81-84   (4 held)
  frames 121-121 (1 held)
scan_drops.py should report these three events. fix_drops.py rebuilds them.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W, H, FPS, FRAMES = 1280, 720, 25, 150
HOLDS = [(41, 42), (81, 84), (121, 121)]  # 1-based, inclusive


def find_ffmpeg():
    import shutil
    local = HERE / ("ffmpeg.exe" if sys.platform.startswith("win") else "ffmpeg")
    found = str(local) if local.exists() else shutil.which("ffmpeg")
    if not found:
        sys.exit("ffmpeg not found. Put it on PATH (see the tutorial) and run again.")
    return found


def bounce(i, speed, span):
    """Position that moves at `speed` px per frame and bounces between 0 and span."""
    pos = (i * speed) % (2 * span)
    return pos if pos <= span else 2 * span - pos


def frame(i):
    y = np.linspace(40, 90, H, dtype=np.uint8)[:, None]
    f = np.dstack([np.repeat(y, W, axis=1)] * 3).copy()
    x1 = 40 + bounce(i, 30, W - 480)
    cv2.rectangle(f, (x1, 100), (x1 + 400, 400), (30, 200, 255), -1)
    x2 = 140 + bounce(i, 20, W - 280)
    cv2.circle(f, (x2, 560), 130, (255, 220, 120), -1)
    cv2.putText(f, "TEST", (x1 + 60, 280), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (20, 20, 20), 6, cv2.LINE_AA)
    return f


def main():
    ap = argparse.ArgumentParser(description="Make a test video with known frame drops.")
    ap.add_argument("--out", type=Path, default=HERE / "test_footage" / "drops_test.mp4")
    a = ap.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    held = {n for first, last in HOLDS for n in range(first, last + 1)}
    proc = subprocess.Popen([find_ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "10",
                             "-pix_fmt", "yuv420p", str(a.out)], stdin=subprocess.PIPE)
    last = None
    for n in range(1, FRAMES + 1):
        cur = last if n in held else frame(n)
        last = cur
        proc.stdin.write(cur.tobytes())
    proc.stdin.close()
    if proc.wait():
        sys.exit("ffmpeg failed.")
    print(f"Wrote {a.out}")
    print("Held frames (counted from 1): " + ", ".join(f"{f}-{l}" for f, l in HOLDS))


if __name__ == "__main__":
    main()
