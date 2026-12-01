# Results, December 1, 2026: plan E17, the display tracker on per-frame CNN detections

- **Spec:** `docs/HANDOFF_tracker_redesign_2026-11-30.md`.
- **Pre-registration:** `docs/PLAN_tracker_redesign.md`, committed before any validation number.
- **Scoring:** each finder was scored **once**, on Phase 3 validation (15 recordings, 27.7 camera-minutes), with 5 seeds paired.
- **Scope:** display only; the alarm path is unchanged.

## Verdict

- **Phase 1 finder: `detect` passes acceptance.** IoU 0.403 against `fast`'s 0.323, which is +0.080 ± 0.005 and higher in 5/5 seeds. On-drone is +0.005 and off-drone time is 0.09 s per minute lower. `src/live_demo.py` now defaults to `detect` with the Phase 1 finder.
- **CNN finder: `detect` fails acceptance on off-drone time.**
  - IoU is much higher: 0.430 against `handoff`'s 0.294, which is +0.136 ± 0.011 (5/5), and on-drone is +0.008 (5/5).
  - But shown off-drone boxes rise from 3.31 to 5.91 s per minute (+2.6 ± 2.3, 5/5 higher).
  - The CNN default stays `handoff`.

## Reproduction check (handoff setup step 5)

- **Result:** `python -m src.demo_replay --finder cnn --out runs/check.json` printed `tracker on-drone 0.641` and `alarms only on-drone 0.425`.
- **Other displays:** every pre-existing display in both E17 runs equals E15b to the printed digit, so the CPU and ARM64 setup reproduces the CUDA numbers.

## Main table (Phase 3 validation, 5 seeds, means; ± is the std over seeds)

| Display | Finder | IoU | on-drone | off-drone s/min | centre error | ID switches /min |
|---|---|---|---|---|---|---|
| alarms only | Phase 1 | 0.075 ± 0.002 | 0.269 | 14.57 | 21.9 px | n/a |
| `handoff` | Phase 1 | 0.200 ± 0.006 | 0.598 | 8.26 | 4.2 px | 186.8 ± 9.4 |
| `fast` calibrated (E15b) | Phase 1 | 0.323 ± 0.009 | 0.602 | 5.99 | 3.8 px | 19.9 ± 3.9 |
| **`detect` (E17)** | Phase 1 | **0.403 ± 0.013** | **0.607** | **5.90** | **3.1 px** | **18.9 ± 1.9** |
| alarms only | CNN, 1 box | 0.160 ± 0.006 | 0.425 | 6.50 | 16.9 px | n/a |
| `handoff` | CNN, 1 box | 0.294 ± 0.018 | 0.641 | **3.31** | 4.0 px | 79.5 ± 14.5 |
| `fast` calibrated (E15b) | CNN, 1 box | 0.315 ± 0.018 | 0.632 | 5.92 | 3.8 px | 8.8 ± 1.7 |
| **`detect` (E17)** | CNN, 1 box | **0.430 ± 0.028** | **0.650** | 5.91 | **2.9 px** | 14.8 ± 4.6 |

**ID switches** are new in E17. `handoff`'s high count comes from its rule: it drops a track whenever its box holds fewer than 5 events, and the next alarm starts a new one.

### Paired differences, `detect` minus the best current display

| Finder (against) | IoU | on-drone | off-drone s/min | centre error | ID switches /min | acceptance |
|---|---|---|---|---|---|---|
| Phase 1 (`fast`) | +0.080 ± 0.005 (5/5) | +0.005 ± 0.002 (5/5) | −0.09 ± 0.09 (1/5 higher) | −0.77 px (0/5 higher) | −1.0 ± 2.3 (2/5 higher) | **PASS** |
| CNN (`handoff`) | +0.136 ± 0.011 (5/5) | +0.008 ± 0.002 (5/5) | **+2.60 ± 2.29 (5/5 higher)** | −1.12 px (0/5 higher) | −64.7 ± 14.9 (0/5 higher) | **FAIL** (off-drone) |

- **Phase 1, per seed:**
  - IoU: +0.073, +0.082, +0.084, +0.085, +0.077;
  - off-drone: −0.10, −0.10, −0.22, −0.08, +0.05.
- **CNN off-drone, per seed:** +0.82, +1.27, +3.82, +1.00, +6.07.

## By drone type (the E12 block; IoU and on-drone, 5-seed means)

| Type (recordings) | Finder | best current: IoU / on-drone | `detect`: IoU / on-drone |
|---|---|---|---|
| **DJI Mini 2** (3) | Phase 1 (`fast`) | 0.276 / 0.512 | **0.332** / 0.514 |
| **DJI Mini 3** (2) | Phase 1 (`fast`) | 0.499 / 0.912 | **0.660** / 0.913 |
| Betafpv air75 (3) | Phase 1 | 0.274 / 0.494 | 0.346 / 0.508 |
| DJI Tello EDU (3) | Phase 1 | 0.358 / 0.636 | 0.365 / 0.636 |
| DarwinFPV cineape20 (3) | Phase 1 | 0.241 / 0.513 | 0.353 / 0.515 |
| mixed (1) | Phase 1 | 0.371 / 0.670 | 0.434 / 0.680 |
| **DJI Mini 2** (3) | CNN (`handoff`) | 0.399 / 0.933 | **0.611** / 0.937 |
| **DJI Mini 3** (2) | CNN (`handoff`) | 0.459 / 0.861 | **0.626** / 0.863 |
| Betafpv air75 (3) | CNN | 0.119 / 0.272 | 0.204 / 0.294 |
| DJI Tello EDU (3) | CNN | 0.388 / 0.861 | 0.507 / 0.862 |
| DarwinFPV cineape20 (3) | CNN | 0.172 / 0.388 | 0.276 / 0.403 |
| mixed (1) | CNN | 0.252 / 0.568 | 0.367 / 0.564 |

### The Minis (closest to the IDEaS Mini 4 Pro)

**IoU against the best current display**, paired:

| Finder | DJI Mini 2 | DJI Mini 3 |
|---|---|---|
| Phase 1 | +0.057 (5/5) | +0.161 (5/5) |
| CNN | +0.212 (5/5) | +0.166 (5/5) |

**Off-drone time** on those recordings only, best current → `detect`, in s per minute:

| Finder | DJI Mini 2 | DJI Mini 3 |
|---|---|---|
| Phase 1 | 2.43 → 2.73 | 2.01 → 1.74 |
| CNN | 5.36 → 4.02 | 1.31 → 3.25 |

So on the CNN, the extra off-drone time doesn't come from the Mini 2 recordings.

## Speed (step 4)

- **Machine:** Max's laptop, a Snapdragon X2 Elite (ARM64, 12 threads, 16 GB) with **no CUDA GPU**. Native ARM64 Python 3.12 and PyTorch 2.15.0+cpu, plugged in, Windows "Balanced" power plan. Output in `runs/e17-speed.json`, from `python -m src.tracker_detect --bench`.
- **Detector,** one 640×480 frame at batch 1, CPU: **30.8 ms mean, 41.3 ms p95**. A re-run gave 30–33 ms mean and 41–45 ms p95. Before the hours of caching, on a cool machine, a 640×360 FRED frame took 12.8 ms mean and 17.7 ms p95, so this CPU's speed depends a lot on how hot it is.
- **Tracker update,** with 4 clutter detections per frame:

  | Tracks | mean | p95 |
  |---|---|---|
  | 1 | 0.09 ms | 0.11 ms |
  | 2 | 0.15 ms | 0.16 ms |
  | 3 | 0.22 ms | 0.22 ms |

  In the replay, over all validation frames, it averaged 0.115 ms (0.23 ms p95).
- **Budget:** detector plus tracker is 31.0 ms mean and 41.5 ms p95 against 33.3 ms, so it's **over budget at p95 on this CPU.** Following the handoff, the live option runs the detector on **every second frame (15 Hz) by default on the CPU** (`--detect-every`, default 2 on CPU and 1 on CUDA). On frames without a detector run, the tracker predicts and counts a miss.

## Live check (step 5): FRED `train/206`, a Mini 2, real time, 40 s, `--video runs/live/detect-206.mp4`

| Run | window mean / p95 | lag p95 | tracker | detector per frame |
|---|---|---|---|---|
| `--tracker detect`, default 15 Hz | 49.3 / 119.6 ms | 124 ms | 0.20 ms mean, 0.39 ms p95 | 28.7 ms mean, 34.6 ms p95 (600 frames) |
| `--tracker detect --detect-every 1` (30 Hz) | 43.5 / 109.6 ms | 113 ms | 0.22 ms mean, 0.40 ms p95 | 22.1 ms mean, 35.8 ms p95 (1,200 frames) |
| `--tracker fast` (previous default), for reference | 70.5 / 148.7 ms | 154 ms | 1.18 ms p95 (step) | n/a |

- **Real time:** all three runs stayed real time (the 250 ms window budget held). At 30 Hz this machine kept up on this recording too, but the p95 detector time is over 33 ms, so 15 Hz remains the CPU default.
- **What the Phase 1 alarm did:** in these 40 s it voted only once, at 6.25 s. The alarm linked to a detection track, which was then shown for the full 1.0 s and hidden at 1,017 ms, as specified. I checked this by tracing the live loop and offline at 15 and 30 Hz.
- **Video caveat:** in the MP4 that box shows for only about 0.25 s. The first windows take about 660 ms while PyTorch warms up, the loop then catches up, and the video, drawn at wall-clock 30 fps, records few frames of those data seconds. This is existing `live_demo` behaviour, not the tracker. **For the IDEaS video, start recording after the first few seconds** or fix the drawing to data time.

## Deviations and things that didn't work

1. **Initial velocity std: 600 px/s instead of 300.** This was decided before scoring and recorded in the plan.
   - With 300, a new track's gate on its second frame is about 41 px. A 1,500 px/s target moves 50 px per frame, so it can never be matched, and the handoff's own self-check fails with 60 IDs in 60 frames.
   - On that synthetic check only, 400 passes with almost no margin; 600 gives a gate of about 70 px.
2. **No CUDA.** Every detector run (Step 1 detections, the `finder_fusion` caches, live) was on the CPU. Detections still matched `window_proposals` to within 0.01 px, and the reproduction check matched exactly.
3. **`src/tracker_detect.py` is a new file;** `src/tracker.py` is unchanged.
4. **`ecf.dll` was built for ARM64** with LLVM-MinGW (`aarch64-w64-mingw32-g++ -O2 -std=c++14 -shared -static`). It's gitignored, as before.
5. **Why the CNN fails, not tested.** `detect`'s CNN off-drone time (5.91) is the same as `fast`'s (5.92). The likely source is the fallback `Tracker("fast")`, which takes every alarm no detection track matches and is known to re-centre onto clutter (E15b caveat). This wasn't measured, and nothing was tuned. A follow-up could log off-drone time by source (detect vs fallback) on **training** recordings.
6. **Display-only additions after scoring:** a `score` and a 2 s `trail` on detection tracks for drawing, and live-demo wiring. Neither changes any tracking state; the self-checks still pass.

## Commits (branch `tracker-redesign` from `origin/demo-2026-11-30`, not pushed)

| Step | Commit |
|---|---|
| 1, per-frame detections | `273d8bd` |
| 2, tracker | `a6d56ad` |
| 3, pre-registration (plan, replay `--detect`, ID switches, `--bench`) | `40203ee` |
| 5, live wiring (`--tracker detect`, `--detect-every`) | `27cc489` |
| 3–4, results, speed and this report | `9462e87` |

**Run artefacts** (gitignored, under `runs/`):
- `frame-detections/val_seed{0-4}.npz`;
- `demo-replay-e17-{phase1,cnn}.{json,log}`;
- `check.json`;
- `e17-speed.json`;
- `live/detect-206.mp4`.
