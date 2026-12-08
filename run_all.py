#!/usr/bin/env python3
"""
run_all.py - unattended batch for every .mov under a folder (recursive).

Step A (daytime, once, you draw one box per footage):
  python run_all.py "E:\\problemfiles" --pick
Step B (overnight, no clicks; ComfyUI must be running):
  python run_all.py "E:\\problemfiles" --workflow comfy_api_1.json
Options: --shutdown (turn PC off at the end) | --cleanup (delete rgba/fixed frames after success, saves disk)
         --fix-args "--min-abs 0.2" | --mask-args "--pad 60" | --only p03 | --retries 1
Safe to stop and re-run: finished footage is skipped. Log: batch_log.txt, summary: batch_summary.txt
"""
import argparse
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from alpha_mask import safe_id  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def discover(root, only):
    vids = []
    for p in sorted(root.rglob("*.mov")):
        if p.name.lower().endswith(".part.mov") or (HERE / "work") in p.parents:
            continue
        if p.stem.endswith("a") and p.with_name(p.stem[:-1] + p.suffix).exists():
            continue  # our own output
        if only and only.lower() not in str(p).lower():
            continue
        vids.append(p)
    return vids


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=ENV, text=True,
                         encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
        log.flush()
    return p.wait()


def wait_comfy(server, minutes):
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(server.rstrip("/") + "/queue", timeout=10).read()
            return True
        except Exception:  # noqa: BLE001
            if time.time() - t0 > minutes * 60:
                return False
            print("Waiting for ComfyUI ...", flush=True)
            time.sleep(15)


def free_comfy(server):
    """Ask ComfyUI to release cached RAM/VRAM so the masking step has memory."""
    try:
        req = urllib.request.Request(server.rstrip("/") + "/free", data=b'{"unload_models": true, "free_memory": true}',
                                     headers={"Content-Type": "application/json"}, method="POST")
        urllib.request.urlopen(req, timeout=20).read()
    except Exception:  # noqa: BLE001
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="footage folder (searched recursively)")
    ap.add_argument("--pick", action="store_true", help="only collect the boxes (interactive), then exit")
    ap.add_argument("--workflow", default=str(HERE / "comfy_api_1.json"))
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--wait-comfy", type=int, default=30, help="minutes to wait for ComfyUI at start")
    ap.add_argument("--retries", type=int, default=1, help="extra passes over failed footage")
    ap.add_argument("--only", default=None, help="only footage whose path contains this text")
    ap.add_argument("--fix-args", default="", help='extra alpha_fix.py arguments, e.g. "--min-abs 0.2"')
    ap.add_argument("--mask-args", default="", help="extra alpha_mask.py arguments")
    ap.add_argument("--cleanup", action="store_true", help="delete rgba/fixed frames after a successful build")
    ap.add_argument("--shutdown", action="store_true", help="shut the PC down when finished")
    a = ap.parse_args()

    root = Path(a.root).resolve()
    vids = discover(root, a.only)
    if not vids:
        sys.exit(f"No .mov files found under {root}")
    py, work = sys.executable, Path(a.work)
    print(f"{len(vids)} footage file(s) found under {root}")

    if a.pick:
        for i, v in enumerate(vids, 1):
            print(f"\n[{i}/{len(vids)}] {v}")
            subprocess.call([py, str(HERE / "alpha_mask.py"), str(v), "--pick-only", "--work", str(work),
                             *shlex.split(a.mask_args)], env=ENV)
        miss = [v for v in vids if not (work / safe_id(v) / "seeds.json").exists()]
        if miss:
            print(f"\n{len(miss)} footage file(s) have NO saved box (read error or skipped):")
            for v in miss:
                print("  ", v)
        else:
            print("\nAll boxes saved. Now run the overnight command (without --pick).")
        return

    if sys.platform.startswith("win"):
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # keep PC awake while running
    if "blend" not in a.fix_args and not wait_comfy(a.server, a.wait_comfy):
        sys.exit("ComfyUI is not reachable. Start it and run again.")

    status = {}
    log = open(HERE / "batch_log.txt", "a", encoding="utf-8")
    todo = list(vids)
    for rnd in range(a.retries + 1):
        failed = []
        if rnd:
            print(f"\n##### retry pass {rnd}: {len(todo)} footage file(s) #####", flush=True)
            wait_comfy(a.server, 10)
        for i, v in enumerate(todo, 1):
            out_root = work / safe_id(v)
            print(f"\n########## [{i}/{len(todo)}] {v} ##########", flush=True)
            log.write(f"\n##### {time.strftime('%H:%M:%S')} {v}\n")
            for attempt in range(2):  # masking can hit out-of-memory while ComfyUI holds RAM
                free_comfy(a.server)
                time.sleep(3)
                rc = run([py, str(HERE / "alpha_mask.py"), str(v), "--no-gui", "--work", str(work),
                          *shlex.split(a.mask_args)], log)
                if rc == 0:
                    break
                print("Masking failed; waiting 30 s and trying once more ...", flush=True)
                time.sleep(30)
            if rc:
                status[v] = "FAILED (mask)"
                failed.append(v)
                continue
            if not out_root.exists() or not list(out_root.glob("s*_p*/meta.json")):
                status[v] = "NO SELECTION (run --pick first)"
                continue
            rc = run([py, str(HERE / "alpha_fix.py"), str(out_root), "--workflow", a.workflow,
                      "--server", a.server, *shlex.split(a.fix_args)], log)
            if rc == 3:
                status[v] = "ABORTED (ComfyUI graph problem)"
                print("Graph problem: stopping the whole batch.")
                todo, failed = [], []
                break
            final = v.with_name(v.stem + "a.mov")
            if rc or not final.exists():
                status[v] = "FAILED (fix/compose)"
                failed.append(v)
                continue
            status[v] = "OK"
            if a.cleanup and (out_root / "composed.json").exists():
                for pd in out_root.glob("s*_p*"):
                    shutil.rmtree(pd / "rgba", ignore_errors=True)
                    shutil.rmtree(pd / "fixed", ignore_errors=True)
        todo = failed
        if not todo:
            break

    lines = [f"{s:34} {v}" for v, s in status.items()]
    n_ok = sum(1 for s in status.values() if s == "OK")
    summary = f"Finished {time.strftime('%Y-%m-%d %H:%M')} | OK {n_ok}/{len(vids)}\n" + "\n".join(lines)
    print("\n" + summary)
    (HERE / "batch_summary.txt").write_text(summary, encoding="utf-8")
    if a.shutdown:
        print("PC will shut down in 2 minutes (cancel: shutdown /a)")
        os.system("shutdown /s /t 120")


if __name__ == "__main__":
    main()

