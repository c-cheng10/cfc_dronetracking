# Handoff, November 30, 2026: redesign the display tracker (plan E17)

**Written for a Claude session on one of Max's computers.** It's self-contained. Do the steps in order, commit at each one, and report back in `docs/RESULTS_tracker_redesign.md`.

## Goal and scope

- **Build a tracker that boxes the drone tightly and continuously,** at 30 Hz or faster, for the live demo and the IDEaS video.
- **Display only.** The alarm decision (finder → `time_gru` → 3 of the last 4 windows) is frozen, because its numbers are in the IDEaS application. Don't change `vote()`, the GRU, its thresholds, the finders or any training code.
- **Deadline:** working, scored and wired into `src/live_demo.py` by **December 4**. The application is due December 8.

## Ground rules (from `CLAUDE.local.md` and Chris)

- **Branches:** work on a new branch, `tracker-redesign`, from `origin/demo-2026-11-30`. Never commit to `chris`, `max` or `main`.
- **Commits:** at each step, under the machine's git user. **No Claude co-author line**, and no "Generated with" line. **Push only when Max or Chris says so.**
- **Fixed in advance:** every constant below is fixed before anything is scored. Validation is scored **once** per setting, 5 seeds, mean ± std, paired by seed. If the design loses, report the loss; don't tune on validation.
- **Closed:** never edit `experiments/phase3_sequences.json`. The test split stays closed.
- **Privacy:** no names, emails or phone numbers in the repo.
- **Downloads:** ask before installing or downloading anything.

## What exists (read these first)

- **`src/tracker.py`:** the current display tracker, with rules:
  - `handoff`: the original. It keeps the alarm box's size, updates at 30 Hz, and follows the centroid of events.
  - `fast`: it snaps to the last 33 ms of events, steps every 11 ms, and sizes the box from the event spread × `SIZE_GAIN` [1.829, 3.696], calibrated on training recordings.
- **`src/demo_replay.py`:** replays the demo loop on Phase 3 validation and scores each display against FRED's annotations at 30 Hz:
  - `on_drone`;
  - `off_drone_s_per_min`;
  - `iou`, the **primary metric**: the mean over annotated drone-steps of the best IoU of any shown box with the drone box, 0 if none;
  - `centre_error_px`.
- **`src/live_demo.py`:** the real-time runner. `Pipeline.frame()` builds detector frames at the camera's native resolution.
- **`src/finder_cnn.py`:** the CNN detector wrapper. `load_detector(run_dir, seed)`; `predict` (imported as `detect`) returns, per frame, the top 30 peaks as (logit, box at half resolution).
- **`docs/PLAN_demo_boxing_2026-11-30.md`:** plans E15 and E15b.

### Results so far (Phase 3 validation, 5 seeds, paired)

| Display | Finder | IoU | on-drone | off-drone s/min | centre error |
|---|---|---|---|---|---|
| alarms only | Phase 1 | 0.075 | 0.269 | 14.6 | 21.9 px |
| `handoff` | Phase 1 | 0.200 | 0.598 | 8.3 | 4.2 px |
| `fast` uncalibrated (E15) | Phase 1 | 0.105 | 0.604 | 6.0 | 3.8 px |
| **`fast` calibrated (E15b)** | Phase 1 | **0.323** | 0.602 | 6.0 | 3.8 px |
| `handoff` | CNN, 1 box | 0.294 | 0.641 | 3.3 | 4.0 px |
| `fast` uncalibrated (E15) | CNN, 1 box | 0.134 | 0.632 | 5.9 | 3.7 px |
| `fast` calibrated (E15b) | CNN, 1 box | 0.315 | 0.631 | 5.9 | 3.8 px |

**Lesson:** box size has to come from something learned (the detector, or a calibrated gain), not from raw event spread.

## Setup on this machine

1. **Repo:** `git fetch origin && git switch -c tracker-redesign origin/demo-2026-11-30`.
2. **Data:** FRED at `data/FRED/` (about 30 GB for the Phase 3 recordings). If it's missing, stop and ask Max; don't download without his OK.
3. **Weights, all in git on this branch:**
   - the GRU: `runs/phase3-2026-11-24/lr0.01/time_gru/`;
   - the detector, seeds 0–4: `runs/fred-detector-phase3/`;
   - the 2-fold detectors: `runs/fred-detector-phase3-folds/`.
4. **Caches** (about 0.5 GB on disk, gitignored): `python -m src.finder_fusion cache`. Use CUDA if available; it takes about an hour.
5. **Check the reproduction:** `python -m src.demo_replay --finder cnn --out runs/check.json`. It must print `tracker on-drone 0.641` and `alarms only on-drone 0.425` (5-seed means). If it doesn't, stop and report.

## Step 1: per-frame detections (`src/frame_detections.py`, new)

For each Phase 3 validation recording and each detector seed 0–4 (`runs/fred-detector-phase3/seed_N.pt`):
- **Frames:** one per 33,333 µs, ending at k × 33,333 µs. Each holds the events in [end − `FRAME_US`, end), built with `event_frame()`, exactly as validated.
- **Detections:** run `detect()` on CUDA in batches. Keep peaks with probability (sigmoid of the logit) ≥ `finder_cnn.MIN_PROB` (0.1), with boxes × `SCALE` in full-resolution pixels. **No merge.**
- **Save** `runs/frame-detections/val_seed{N}.npz` per recording: `frame_end_us`, `frame_index`, `prob`, `box` (n×4).
- **Self-check:** for 20 windows of one recording, the frames ending at the window's 1/3, 2/3 and 3/3 points reproduce `finder_cnn.window_proposals(..., raw=...)`'s pre-merge boxes within 0.01 px.

## Step 2: the tracker (rule `detect` in `src/tracker.py`, or a new `src/tracker_detect.py`)

**Fixed constants** (write them into the plan in Step 3 before scoring):

| Part | Rule |
|---|---|
| State per track | Kalman filter on [cx, cy, vx, vy, w, h], constant velocity, dt = 33,333 µs |
| Process noise | acceleration std 1,500 px/s² on position and velocity; random walk of 2 px per frame on w and h |
| Measurement noise | 2 px std on the centre, 4 px on w and h; initial velocity std 300 px/s |
| Detection classes | high: probability ≥ 0.5; low: 0.1 to 0.5 |
| Gate | a detection can match a track if its centre is within 10 px + 3 × sqrt(max position variance) of the predicted centre. Cost is distance / gate |
| Matching (ByteTrack-style) | stage 1: high detections to all tracks. Stage 2: low detections to the tracks still unmatched. Greedy by ascending cost (scipy isn't installed on Chris's laptop; greedy is fine with a few tracks) |
| Births | an unmatched high detection with probability ≥ 0.6 starts a tentative track |
| Tentative to active | after 3 matches within 5 frames; otherwise deleted |
| Deaths | a track with no match coasts on its prediction for up to 15 frames (0.5 s), then is deleted |
| Box shown | the Kalman state's (cx, cy, w, h) |

**Linking to the frozen alarm (what is displayed):**
- A voted alarm (window end time, box) **confirms** the active or tentative track whose predicted centre lies inside the alarm box grown by 25 px, choosing the nearest centre to the alarm box's centre. That track becomes displayed, with its alarm time recorded.
- **If no detection track matches the alarm**, fall back to the existing `Tracker("fast")` for that alarm, so the display is never worse than E15b because the detector missed. Show the fallback track the same way.
- **Displayed tracks:**
  - **confirmed** (solid box) while the last linked alarm is under 0.3 s old;
  - **COASTING** (dashed) from 0.3 s to 1.0 s;
  - **hidden** after 1.0 s without a linked alarm. The track can live on internally, but never displays without an alarm.

  This matches the current honesty rules: no box is ever shown without a voted alarm in the last 1 s.

**Self-check (assert-based, in the file):**
- a synthetic target moving at 1,500 px/s with one detection per frame is tracked within 3 px, with a single ID;
- a target with a 10-frame detection gap keeps its ID;
- two crossing targets keep their IDs;
- no track is displayed before an alarm.

## Step 3: pre-register E17, then score once

1. **Pre-register.** Add the constants above and the comparison to `docs/PLAN_tracker_redesign.md`. **Commit it before running.**
2. **Score.** Extend `src/demo_replay.py` with a display `detect`, fed by `runs/frame-detections/val_seed{N}.npz`. Detector seed N goes with GRU seed N, for **both** finders' alarms (Phase 1, and CNN at 1 box). The tracker always uses the CNN's per-frame detections. Score on the same 33,333 µs grid as the other displays.
3. **Primary metric:** IoU, `detect` minus the best current display for that finder, paired, 5/5 reported. That's `fast` calibrated for Phase 1, and `handoff` for the CNN: `fast` raised IoU there by 0.021 (5/5) but failed the acceptance rule on on-drone (−0.010, 0/5) and off-drone (5.9 against 3.3 s per minute).
4. **Secondary metrics:** on-drone, off-drone s/min, centre error, and **ID switches per minute** (new). Count a switch when the shown box covering a given annotated drone changes track ID between consecutive covered steps.
5. **Report** by drone type as well (the E12 block in `demo_replay.py`). **The DJI Mini 2 and Mini 3 matter most,** because IDEaS flies a Mini 4 Pro.

**Acceptance:** `detect` becomes the live default if, against the best current display, its IoU is higher in 5/5 seeds, on-drone is no more than 0.01 lower, and off-drone s/min is no higher. Otherwise report it and leave the default alone.

## Step 4: speed

- **On the GPU,** time the detector on one 640×480 frame (batch 1, as live) and one tracker update with 1–3 tracks. The budget is 33 ms per frame for both together. **Report the mean and 95th percentile** on this machine and say which GPU it is.
- **Without a GPU:** report the CPU time. If it's over budget, run the detector on every second frame (15 Hz) and say so.

## Step 5: wire it into `src/live_demo.py` (only if it passed acceptance)

- **Option:** `--tracker detect`. Run the detector on every 33 ms frame, on the camera's frames via `Pipeline.frame()` and `--cnn-upscale`, or on FRED with `event_frame()`.
- **Keep the alarm path exactly as it is.**
- **Check it** on FRED training recording `train/206` (a Mini 2) in real time: `--seconds 40 --video runs/live/detect-206.mp4`. Report the 95th percentile per window, the tracker ms and the lag.

## Report back (`docs/RESULTS_tracker_redesign.md`)

- the table above with a `detect` row for each finder, the paired differences, the by-type block, ID switches per minute and the speed numbers;
- anything that didn't work, and any deviation from the fixed constants, with the reason;
- the commits for each step.

Tell Max or Chris, then push only when they say so.

## Not in scope here (after December 8)

- **The alarm:** track-level evidence, faster alarms, a GRU on tracks.
- **Motion-compensated crops** for fast drones.
- **Retraining the detector** at 640×480 (Max's data lane).
