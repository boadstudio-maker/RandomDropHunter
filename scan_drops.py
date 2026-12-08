"""
scan_drops.py - report suspected dropped frames in ordinary footage (no alpha, no ComfyUI).

  python scan_drops.py "D:\\Footage\\shot.mp4"
  python scan_drops.py "D:\\Footage" --only ep02 --report out\\drops.csv

Writes a CSV only; nothing is modified. Repair is planned as a separate step (see README).
"""
import argparse
import csv
import os
import statistics
import tempfile
from collections import deque
import sys
from pathlib import Path

import cv2

FORMATS = {".mov", ".mp4", ".m4v", ".mkv", ".avi", ".webm", ".mxf"}


def scan(path):
    cap = cv2.VideoCapture(str(path))
    previous = None
    intervals = deque(maxlen=15)
    prior_time = None
    prior_motion = 0
    hold = None
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            fps = cap.get(cv2.CAP_PROP_FPS)
            seconds = timestamp / 1000 if timestamp > 0 or count == 1 else (
                (count - 1) / fps if fps > 0 else None)
            height, width = frame.shape[:2]
            size = (min(320, width), max(1, round(height * min(320, width) / width)))
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            if previous is not None:
                motion = cv2.absdiff(previous, small).mean()
                if motion <= 0.6:
                    if hold is None:
                        hold = (count, seconds, prior_motion)
                else:
                    if hold and min(hold[2], motion) >= 2.0:
                        yield "possible_hold", hold[0], count - 1, hold[1], ""
                    hold = None
                prior_motion = motion
            if prior_time is not None and timestamp > prior_time:
                delta = timestamp - prior_time
                if len(intervals) >= 4 and delta > 1.65 * statistics.median(intervals):
                    yield "timestamp_gap", count, count, seconds, f"{delta:.2f} ms"
                intervals.append(delta)
            previous, prior_time = small, timestamp
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if count == 0 or expected > count + 1:
            raise ValueError(f"decoded {count} frames, container reports {expected:g}")
    finally:
        cap.release()


def report(root, destination, only=None):
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    files = [p for p in files if p.is_file() and p.suffix.lower() in FORMATS
             and (not only or only.lower() in str(p).lower())]
    if not files:
        raise SystemExit("No supported video files found.")
    if destination.suffix.lower() != ".csv":
        raise SystemExit("Choose a .csv report filename.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="",
                                     dir=destination.parent, delete=False) as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "event", "first_frame", "last_frame", "seconds", "detail"])
        for path in files:
            print(f"Scanning {path}", flush=True)
            found = False
            try:
                for kind, first, last, seconds, detail in scan(path):
                    writer.writerow([path, kind, first, last,
                                     "" if seconds is None else round(seconds, 4), detail])
                    found = True
                if not found:
                    writer.writerow([path, "no_candidates", "", "", "", ""])
            except (cv2.error, ValueError, OSError) as exc:
                writer.writerow([path, "scan_error", "", "", "", str(exc)])
                failed += 1
    os.replace(stream.name, destination)
    print(f"Report: {destination} ({len(files)} clips, {failed} errors)")
    return int(bool(failed))


def main():
    ap = argparse.ArgumentParser(description="Scan footage for suspected dropped frames and write a CSV.")
    ap.add_argument("path", type=Path, help="a video file or a folder (searched recursively)")
    ap.add_argument("--report", type=Path, default=Path("frame_drops.csv"), help="CSV output path (replaced on each run)")
    ap.add_argument("--only", default=None, help="only files whose path contains this text")
    a = ap.parse_args()
    if not a.path.exists():
        sys.exit(f"Not found: {a.path}")
    sys.exit(report(a.path.resolve(), a.report, a.only))


if __name__ == "__main__":
    main()
