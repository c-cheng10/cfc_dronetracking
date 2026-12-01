# Plan E17, November 30, 2026: a display tracker on the CNN's per-frame detections (fixed before scoring)

Spec: `docs/HANDOFF_tracker_redesign_2026-11-30.md`. Scope is **display only**: the alarm decision (finder → `time_gru` → 3 of the last 4 windows) is frozen. Nothing here changes `vote()`, the GRU, its thresholds, the finders or any training code.

This file was committed **before** any E17 validation number was computed. Validation is scored once.

## Step 1: per-frame detections (`src/frame_detections.py`)

- **Frames:** one per 33,333 µs, the k-th ending at k × 33,333 µs, holding the events in [end − `FRAME_US` (33,300 µs), end), built with `event_frame()` from the raw events (no hot-pixel mask), exactly as `finder_cnn.window_proposals` builds them.
- **Detections:** detector seeds 0–4 from `runs/fred-detector-phase3/`. Peaks with sigmoid(logit) ≥ `finder_cnn.MIN_PROB` (0.1), boxes × `SCALE` (2) in full-resolution pixels. No merge.
- **Output:** `runs/frame-detections/val_seed{N}.npz`, one file per seed, with one row per detection: `recording`, `frame_end_us`, `frame_index`, `prob`, `box`. It also holds `names` and `n_frames`.
- **Self-check, run before the output is written:** frames ending at the 1/3, 2/3 and 3/3 points of 20 evenly spaced windows of the first validation recording reproduce `window_proposals(..., raw=...)`'s pre-merge peaks with probability ≥ 0.1, to within 0.01 px.

## Step 2: the tracker (`src/tracker_detect.py`, new file; `src/tracker.py` is unchanged)

| Part | Rule |
|---|---|
| State per track | Kalman filter on [cx, cy, vx, vy, w, h], constant velocity, dt = 33,333 µs |
| Process noise | acceleration std 1,500 px/s² on position and velocity (white-acceleration block); random walk of 2 px per frame on w and h |
| Measurement noise | 2 px std on the centre, 4 px on w and h. Measurement = the detection's [cx, cy, w, h] |
| Initial state | the detection's centre and size, velocity 0. Covariance: 2 px on the centre, 4 px on the size, **600 px/s on the velocity** (deviation, see below) |
| Detection classes | high: probability ≥ 0.5; low: 0.1 to 0.5 |
| Gate | a detection can match a track if its centre is within 10 px + 3 × sqrt(max position variance) of the predicted centre. Cost = distance / gate |
| Matching | stage 1: high detections to all tracks (active and tentative). Stage 2: low detections to the tracks still unmatched. Greedy by ascending cost |
| Births | an unmatched high detection with probability ≥ 0.6 starts a tentative track. The birth detection counts as its first match |
| Tentative to active | 3 matches within the 5 frames starting at birth (the birth frame counts); otherwise deleted at the 5th frame |
| Deaths | a track with no match coasts on its prediction; after more than 15 consecutive unmatched frames (0.5 s) it's deleted |
| Box shown | the Kalman state's (cx, cy, w, h) after the frame's update |

### Linking to the frozen alarm

- **Linking.** Alarms are handled at the first 11,111 µs step at or after the alarm time (the window end). This is the same cadence as rule `fast`. An alarm confirms the active or tentative detection track whose centre, extrapolated to the alarm time on its velocity, lies inside the alarm box grown by 25 px. The nearest such centre to the alarm box's centre wins. That track becomes displayed, with its alarm time recorded.
- **Fallback.** With no such track, the alarm goes to a fallback `Tracker("fast")`, which sees only those alarms and steps every 11,111 µs on the last 33 ms of hot-pixel-masked events, as in E15b.
- **What is shown at time t:**
  - a detection track with a linked alarm: solid while the alarm is under 0.3 s old, dashed (coasting) up to 1.0 s, hidden after. Nothing is shown before its first linked alarm;
  - plus the fallback tracker's live tracks, which already follow the same 0.3 s / 1.0 s rule.

  So no box is ever shown without a voted alarm in the last 1 s.
- **Order at each frame step (k × 33,333 µs):** pending alarms, then the frame's detections (predict, two-stage match, update, births, deaths), then the fallback step, then scoring.

### Self-checks (asserts in `src/tracker_detect.py`)

1. A target at 1,500 px/s with one detection per frame (1 px noise) is tracked within 3 px after frame 15, with a single ID.
2. A target at 300 px/s with a 10-frame detection gap keeps its ID.
3. Two crossing targets keep their IDs.
4. Nothing is shown before an alarm, a confirmed track turns coasting after 0.3 s and is hidden after 1 s.
5. An alarm with no detection track goes to the fallback, which is shown.

### Deviation from the handoff's constants (decided before any scoring)

- **What changed.** The handoff fixed the initial velocity std at 300 px/s. With 300, a new track's gate on its second frame is 10 + 3 × sqrt(4 + 300² × dt² + …) ≈ 41 px. A 1,500 px/s target moves 50 px per frame, so it's never matched, and every frame starts a new track. The handoff's own self-check 1 fails: 60 IDs in 60 frames.
- **Sweep.** On self-check 1 only, never on FRED data, 300 fails, 400 passes with almost no margin, and 450 to 900 pass with identical error.
- **Choice.** **600 px/s**, the smallest round value with a clear margin: a gate of about 70 px against 50 px of motion per frame.
- **Everything else is as the handoff specifies.**

## Step 3: scoring (`src/demo_replay.py --detect runs/frame-detections`)

- **Data:** Phase 3 validation, 5 seeds paired. Detector seed N's per-frame detections go with GRU seed N's alarms, for **both** finders:
  - Phase 1, 1 box;
  - CNN, 1 box, detector seed N.
- **Grid:** everything is scored on the existing 33,333 µs grid against the nearest annotation (within half a step).
- **Primary:** IoU, `detect` minus the best current display for that finder, paired by seed, reported as k/5 higher:
  - Phase 1: `fast` (E15b, calibrated);
  - CNN: `handoff`.
- **Secondary:** on-drone, off-drone s/min, centre error, and **ID switches per minute**.
  - An ID switch is counted when the box covering an annotated drone has a different track ID from the box that covered the same drone at its previous covered step. Covering means its centre is inside the drone box grown by 25 px; with several covering boxes, the nearest centre is used.
  - ID switches are counted for `handoff`, `fast` and `detect`, not for alarms only.
  - Fallback tracks have their own IDs (offset by 1,000,000), so a hand-over between a detection track and a fallback track counts as a switch.
- **By drone type:** the E12 block, with the DJI Mini 2 and Mini 3 called out.
- **Acceptance:** `detect` becomes the live default for a finder only if, against the best current display, all three hold:
  - IoU is higher in 5/5 seeds;
  - the mean on-drone is no more than 0.01 lower;
  - the mean off-drone s/min is no higher.

  Otherwise the result is reported and the default stays.
- **Runs:**
  1. `python -m src.demo_replay --finder phase1 --detect runs/frame-detections --out runs/demo-replay-e17-phase1.json`
  2. `python -m src.demo_replay --finder cnn --detect runs/frame-detections --out runs/demo-replay-e17-cnn.json`

  Each is run once. The existing displays' numbers must equal E15b's. If they don't, that's reported before anything is read off the `detect` row.

## Machine (affects Step 4 only)

- **Hardware:** Max's Windows laptop, a Snapdragon X2 Elite (ARM64, 12 cores, 16 GB) with no CUDA GPU.
- **Software:** native ARM64 Python 3.12 and PyTorch 2.15.0+cpu. `third_party/ecf/ecf.dll` built for ARM64 with LLVM-MinGW.
- **What runs on the CPU:** every detector run, including the Step 1 detections and the `finder_fusion` caches. Detections don't depend on the device beyond float rounding, and the reproduction check in the handoff's setup step 5 confirms this before scoring.
- **Speed:** Step 4 reports CPU times. If the detector plus the tracker exceed 33 ms per frame, the live option runs the detector on every second frame (15 Hz), and the report says so.
