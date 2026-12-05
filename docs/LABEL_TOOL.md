# Labelling tool: boxes on our own event footage

Max with Claude Code, December 4, 2026. Code in `src/label_tool/`. It runs in a browser: the event recording underneath, the phone video on top at an opacity you choose, and a timeline below where boxes are keyframed.

## Start it

```
python -m src.label_tool --raw runs/live/20261204-151756.raw --video C:/Users/maxsi/Downloads/IMG_2779.MOV
```

Then open http://127.0.0.1:8765 (it opens by itself unless you pass `--no-browser`). Use the OpenEB venv (`C:\dev_area\venv\openeb-env`). Without `--video` you get the events alone.

The first start with a video re-encodes it, which took about 27 minutes for IMG_2779 (4K HEVC at 60 fps, 15 min). Browsers can't seek HEVC well and this laptop has no ffmpeg, so `src/label_tool/prepare.py` decodes it with OpenCV and writes H.264 at 1080p and a steady 30 fps with Windows' own encoder, to `runs/label/IMG_2779_1080p30.mp4`. Each output frame is the source frame nearest k/30 s, so video time stays true to within 8 ms. Windows' encoder sets its own bitrate (about 1 bit per pixel per frame, 59 Mbit/s), so the file is large, 7.1 GB. It also puts a keyframe only every 128 frames, so every seek cost Chrome 0.1 to 0.2 s. For the paused view the tool therefore decodes every frame once into 720p JPEGs at quality 80 (`src/label_tool/frames.py`, `runs/label/<video>.frames.bin` plus an index), in the background while you work. For IMG_2779 that took 342 s (80 frames/s) and 5.6 GB, about 206 KB a frame. 1080p JPEGs of the same courtyard came to 565 KB each, which would have been 15 GB. After that a frame step or a jump takes 10 to 30 ms. Until it finishes, the panel shows its progress and the page seeks the video instead. Playback always uses the video. The events are cached the first time too, as `runs/label/<raw stem>_events.npy` (5 s and 0.3 GB for run 3). Later starts take seconds. All of this sits in `runs/label/`, about 13 GB for run 3 with IMG_2779, outside git; deleting it only costs the time to rebuild.

IMG_2779 goes with run 3, not run 2. The phone's clock puts its first frame at 15:17:47, and it runs 15:07. Run 2 is 15:01:09 to 15:17:07, and run 3 is 15:17:56 to 15:32:58. So the tool starts the phone clip 9 s before run 3's first event. To label run 2's cut, use `--raw runs/live/20261204-150109_cut.raw`, plus `--video` with that run's phone video if there is one. The labels use the original timestamps, so they also hold for the uncut run 2.

## Workflow

1. **Line the phone video up in space (ALIGN mode).** Drag the video to move it, and drag a corner to pin that corner (a perspective fit). Shift+wheel scales it about the cursor, Alt+wheel rotates it, and Alt+arrows nudge it 1 px. The panel has buttons for the same moves. Opacity, Difference blend and O (overlay on and off) help to see the match. Line up things far away (trees, roofline, the drone itself): the two lenses sit a few centimetres apart, so near objects never line up exactly.
2. **Line it up in time.** The clip starts where the phone's clock says. Fix the rest with the nudge buttons (1 s, 0.1 s, 0.01 s), or drag the iPhone clip on the timeline. A fast movement both cameras see, like a hand wave or the drone's take-off, is the easiest check. The razor (C) can cut the phone clip into pieces that can be moved or deleted one at a time.
3. **Lock it** (L or the big button). The overlay then stops taking the mouse, and the stage draws boxes.
4. **Label.** Go to a frame where the drone shows and drag a box around it. That makes a keyframe at that frame. Move on, and when the box no longer fits, drag it, resize it, or draw a new one, which makes another keyframe. Between two keyframes the box moves in a straight line (linear in time). After the last keyframe it stays where it is, so a hovering drone needs only one keyframe. Where the drone leaves the frame or can't be seen, press X (or click the label track with the razor). From there on there's no box until the next one you draw.
5. **Check.** Up and down jump between keyframes, and K pins the box shown now as a keyframe. Drag a diamond on the timeline to move a keyframe, drag a stretch to move all of its keyframes, and use Delete to remove what's selected (or the keyframe under the playhead). Ctrl+Z undoes. The panel warns while a box runs to the end of the recording.
6. **Export** (the button in the panel). See below.

Everything saves as you go to `experiments/labels/<stamp>.json`, which is in git and holds the keyframes, the alignment and the view settings. A copy is kept every 2 minutes in `runs/label/backup/<stamp>/`.

The event view draws the last 33 ms of events by default, ON events white and OFF blue as in the live demo. The window slider goes from 1 to 200 ms, which helps with a far drone that fires few events. The wheel zooms the stage, right-drag pans it, and F fits it. On the timeline the wheel zooms, Shift+wheel or right-drag scrolls, and \ fits. The events track shows the event rate, and a cut recording's cut stretches are hatched.

## Keys

| Key | What it does |
|---|---|
| Space | play, pause |
| Left, Right | one frame (1/30 s; Shift: 1 s) |
| Up, Down | previous, next keyframe |
| drag on the stage | draw a box: a keyframe at this frame |
| K | keyframe the box shown now |
| X, Ctrl+K | drone gone from here |
| Delete | delete the selection, or the keyframe under the playhead |
| V, C | selection tool, razor tool |
| L | lock or unlock the alignment |
| O, [ ] | overlay on and off, opacity down and up |
| F, \ | fit the stage, fit the timeline |
| Ctrl+Z, Ctrl+Shift+Z | undo, redo |

## What the export writes

Training reads recordings in FRED's layout (`src/data/silky_convert.py`, `phase1_find.load_tracks`). A sequence directory holds `Event/events.npy` (x and y uint16, p uint8, t uint32 in us) and `coordinates.txt`, one line per annotated frame:

```
301.000000: 384.2, 251.2, 419.8, 281.2, 1, DJI Mini 4K
```

That is the time in seconds, the box corners in pixels, the drone id and the class. FRED annotates at 30 Hz, a frame with no drone has no line, and a window's box is the union of its frames' boxes (`gt_in_window`). So the export samples the keyframed box every 1/30 s wherever a box is shown, skips a cut recording's cut stretches, and clips each box to the 640x480 sensor. Times are seconds from the original recording's first event, the same as the replay video's banner and the cut lists. It writes:

- `data/ours/ours/<stamp digits>/<stamp digits>/coordinates.txt`, `Event/events.npy` and `labels.json` (the keyframes and an export summary). The sequence name is `ours/20261204151756`, numeric because `thin_gru` seeds its random generator with the number. `data/` isn't in git.
- `experiments/labels/<stamp>_coordinates.txt`, the same lines, in git.

Every frame without a box counts as "no drone" in training, as in FRED. So label a whole recording before training on it, or cut out what you won't label (`src/cut_recording.py`).

Not done yet: the training loaders' `converted()` (`src/data/silky_training.py`) sets the sensor to converted FRED's 426x240. Our recordings are 640x480, so training on them needs the same patch with our size.

## Files

| File | What |
|---|---|
| `src/label_tool/__main__.py` | the server: events in 0.5 s chunks, the video with seeking, single frames, saving, export |
| `src/label_tool/prepare.py` | event cache, video re-encode, the phone's clock time |
| `src/label_tool/frames.py` | every video frame as a JPEG for the paused view (run it on a video to self-test) |
| `src/label_tool/export.py` | keyframes to `coordinates.txt` (`--check`: self-test) |
| `src/label_tool/static/` | the page (`index.html`, `app.js`, `style.css`) |
| `.claude/launch.json` | `label-tool` (run 3 + IMG_2779) and `label-tool-test` for the desktop app's preview |
