# RandomDropHunter

Find and repair random frame drops (held, duplicated frames) in video. Detection works on any footage. Repair rebuilds the missing frames with RIFE in ComfyUI.

Four separate tools:

1. Alpha footage repair (run_all.py): select a subject directly in alpha footage and repair its held frames.
2. Shot repair (scan_shots.py, edit_plan.py, batch_fix.py): repair only the problem region of each shot in an edited film.
3. Drop scan (scan_drops.py): find random drops in any footage and write a CSV.
4. Drop repair (fix_drops.py): rebuild the drops that tool 3 finds, over the whole frame.

Beginner tutorials: [English](docs/TUTORIAL_EN.md) · [فارسی](docs/TUTORIAL_FA.md).

Extras: `check_setup.py` checks the whole installation, `make_test_video.py` makes a video with known drops to try the tools, and the `bat` folder has drag-and-drop launchers for Windows.

## Alpha footage repair

Repair held frames in footage with an alpha channel. Select the subject in each MOV, then process a whole folder using ComfyUI and RIFE. The default output isolates the subject and writes ProRes 4444 with alpha next to the source. For example, shot01.mov produces shot01a.mov. Reserve that output name for the tool.

## Setup on Windows

Install Python with Tkinter and FFmpeg with ffprobe and the ProRes encoder. Put ffmpeg and ffprobe on PATH. From this folder, run the following in PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
~~~

Start ComfyUI locally. The default server is http://127.0.0.1:8188. If your installation uses a different port, pass --server with its URL. The bundled API workflow uses FrameInterpolationModelLoader and FrameInterpolate. Download [rife_v4.25.safetensors](https://huggingface.co/Comfy-Org/Frame-Interpolation/blob/main/frame_interpolation/rife_v4.25.safetensors) and check that the model appears in the loader. Model weights and ComfyUI are separate installations. The runner supplies the input video at runtime.

## Run

Start with a folder containing a copy of one representative alpha MOV. Draw the selection around the subject when the picker opens. Keep the work folder between commands.

~~~powershell
.\.venv\Scripts\python run_all.py "D:\Footage" --pick
.\.venv\Scripts\python run_all.py "D:\Footage"
~~~

The search includes subfolders. Use --only with a filename fragment to limit a batch. Tracking data, crops and intermediate frames live in work/. Read batch_summary.txt for the per-clip result and batch_log.txt for details. Review the final MOV including its alpha channel before starting a large batch.

For a local pipeline check using blended frames, run the second command with --fix-args="--engine blend". Use --fix-args="--keep-people" to retain the other subjects. Run each script with --help for its options.

## Scan ordinary footage for possible frame drops

A standalone script. It does not use run_all.py, alpha or ComfyUI, and it only writes a CSV.

~~~powershell
python scan_drops.py "D:\Footage\shot.mp4"
python scan_drops.py "D:\Footage" --only ep02 --report out\drops.csv
~~~

Accepts a single file or a folder (recursive). Supports MOV, MP4, M4V, MKV, AVI, WebM and MXF when the installed OpenCV decoder supports the codec. The report defaults to frame_drops.csv in the current folder. Running again replaces it.

Frame numbers start at 1. possible_hold marks a run of near-identical whole frames bounded by visible changes on both sides. timestamp_gap marks the first decoded frame after an unusually long presentation interval relative to the preceding intervals. no_candidates and scan_error report clean and unreadable files. Check candidates in your editor. Intentional pauses and variable frame rates can trigger results. Holds at clip boundaries, holds in only part of the picture, and missing frames with continuous timestamps and no repeated picture can go undetected.

To repair what it finds, use fix_drops.py (next section).

## Repair random drops in ordinary footage

Whole-frame repair for the events that scan_drops.py finds. With ComfyUI running:

~~~powershell
python fix_drops.py "D:\Footage\shot.mp4" --dry-run
python fix_drops.py "D:\Footage\shot.mp4"
~~~

Without --report it scans the video first. To reuse a CSV from scan_drops.py, pass --report frame_drops.csv. --dry-run lists the repairs and changes nothing. For every possible_hold it takes the last real frame before the hold and the first real frame after it, and RIFE rebuilds the held frames between them. The whole video is encoded to H.264 in shot_fixed.mp4 with source audio copied when compatible. This path assumes constant frame rate. Intermediate files and finished events live in shot_dropfix, and a second run skips finished events. Use --redo to rebuild them.

Holds longer than --max-gap frames (default 8) are skipped as probably intentional. timestamp_gap events are listed but not repaired, because there is no repeated picture to rebuild. A failed event keeps its original frames and is reported, and running again retries it. Review the result before using it, because interpolation can smear fast or occluded motion. For a local pipeline check without ComfyUI, add --engine blend. It cross-fades the two real frames, so it is for testing only.

## Repair selected shots in an edited film

With ComfyUI running, scan the edited master and apply its shot plan:

~~~powershell
python scan_shots.py "episode.mp4"
python batch_fix.py "episode.mp4" --workflow comfy_api_1.json
~~~

Review the shot report and previews in episode_scan. Optionally adjust regions with edit_plan.py before repair. By default isolated regions are processed. Use --shots 3,5 to restrict repair to named shots. Complex regions require --include-complex. Repaired regions are composited onto the original frame sequence. The whole video is encoded to H.264 in episode_fixed.mp4 with source audio copied when compatible. This path assumes constant frame rate. Review the log for failed regions.

## About

Designed and tested by Mostafa Mohseni boad , motion graphic designer and virtual production expert. Code written by Claude, the AI assistant made by Anthropic, working from his ideas and direction. The ComfyUI settings in this project are the ones that worked on his real footage after many rounds of testing.

Questions? Ask Mostafa:

- Instagram: [boadstudio](https://instagram.com/boadstudio)
- Telegram: [boadstudios](https://t.me/boadstudios)
- LinkedIn: [linkedin.com/in/mohseniboad](https://www.linkedin.com/in/mohseniboad/)

The best way to get help is what Mostafa did himself: give the whole project to your own Claude and ask it to guide you step by step. Everything it needs, from the code to the tutorial, is in this repository.

## License

You may use, modify, extend and share this project for non-commercial purposes under the [RandomDropHunter Non-Commercial License](LICENSE). Commercial use, including paid video production, requires separate written permission. Third-party dependencies and model weights have their own licenses.
