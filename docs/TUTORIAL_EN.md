# RandomDropHunter tutorial

[آموزش فارسی](TUTORIAL_FA.md)

Choose whole-frame repair when the entire picture freezes. For a single subject that freezes while the rest of the scene moves, use shot-region repair. For a subject on a transparent background, use the alpha workflow.

## 1. Install on Windows

Install Python with Tkinter and FFmpeg with ffprobe and the ProRes encoder. Put ffmpeg and ffprobe on PATH. From this folder, run the following in PowerShell.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
ffmpeg -version
ffprobe -version
~~~

Start ComfyUI locally. The default server is http://127.0.0.1:8188. If your installation uses a different port, pass --server with its URL. The bundled API workflow uses FrameInterpolationModelLoader and FrameInterpolate. Download [rife_v4.25.safetensors](https://huggingface.co/Comfy-Org/Frame-Interpolation/blob/main/frame_interpolation/rife_v4.25.safetensors) and check that the model appears in the loader. Model weights and ComfyUI are separate installations. The runner supplies the input video at runtime.


Open PowerShell in the folder containing requirements.txt. After installing the requirements, activate the environment for the remaining commands:
~~~powershell
.\.venv\Scripts\Activate.ps1
python check_setup.py --skip-comfy
python check_setup.py
~~~
If activation is unavailable, substitute .\.venv\Scripts\python.exe for python. The full check requires ComfyUI to be running. Confirm the model check reports OK.

## 2. Try a clip with known holds

~~~powershell
python make_test_video.py
python scan_drops.py "test_footage/drops_test.mp4"
python fix_drops.py "test_footage/drops_test.mp4" --dry-run
python fix_drops.py "test_footage/drops_test.mp4" --engine blend
~~~

Compare the CSV against frames 41–42, 81–84 and 121 (counting from 1). Open drops_test_fixed.mp4 beside the test clip and step through those frames. To test the actual RIFE model on the same clip, start ComfyUI and run the repair again with --engine comfy --redo. This prevents reuse of the blended frames.

## 3. Alpha footage repair with alpha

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


## Review shot selections

~~~powershell
python edit_plan.py "episode.mp4" --list
python edit_plan.py "episode.mp4" --shot 7
~~~
Scrub through the shot, draw a box covering the full motion, press Enter to add it, then choose Done. Yellow boxes are previous selections. Green preview boxes identify isolated regions and red boxes flag complex motion.

## Desktop launchers and troubleshooting

The bat folder contains numbered Windows launchers for all four workflows. Drag the requested video or folder onto the corresponding launcher. For subject footage, run the picker before starting the batch.

| Symptom | Action |
|---|---|
| Model missing | Download the linked file, install it in the configured frame interpolation model directory, restart ComfyUI and run check_setup.py. |
| Cannot reach ComfyUI | Check the URL shown by ComfyUI and pass it with --server. |
| Output image count mismatch | Use the bundled API JSON with exactly one Save Image output. The code sets the multiplier at runtime. |
| Upload fails | For commands supporting --comfy-input, supply the local input folder of the running server. |
| A clean pause is flagged | Review the CSV and run a dry run before processing the full clip. |
| Different settings produced the same whole-frame result | Use --redo to regenerate cached events. |

The supplied Persian guide records real-footage use of the RIFE graph and synthetic tests of whole-frame repair in blend mode. Test the whole-frame ComfyUI path on a short representative clip before a full production run.

## License

Use, modify and share this project for non-commercial purposes. Paid client work and commercial productions require prior written permission. [License](../LICENSE)
