# Handoff: convert event datasets to our SilkyEvCam, test the models on them, then retrain

December 1, 2026. Max with Claude Code, for Max's other machine (the one with the datasets). Branch `demo-2026-11-30`.

## Why

On December 1 we flew a drone in front of our camera (results in `docs/LIVE_DEMO_RESULTS_2026-11-30.md`). The camera sees it: a 280–330 Hz blade-pass peak shows up in the events at about 10 m, sometimes from only 250–650 events in a 32 px patch. The models miss it. At range the CNN mostly proposes no box at all (it boxed something in 12–31% of windows), and when its box is on the drone the GRU scores it −7 to −11 against a threshold of −0.138. Close up, it confirms the drone.

The main cause we found is scale. FRED was recorded through an 8 mm lens, like ours, but on 4.86 µm pixels against our 15 µm. The CNN was trained on FRED frames halved to 640×360, which is 1.22 mrad per pixel; our camera is 1.875 mrad per pixel. So the models learned drones that look 1.54× bigger than ours at the same distance: our drone at 10 m looks like a FRED drone at about 15 m. Event density differs too, because each training pixel summed 4 sensor pixels.

The plan: convert the training data to look like our camera, measure how the current models do on it, then retrain on it. This handoff covers the first two steps and sets up the third.

## Our camera: what to convert to

| | |
|---|---|
| Camera | CenturyArks SilkyEvCam Gen3.1 (Prophesee Gen3 sensor), USB `VID_31F7&PID_0002`, firmware v03.09.00C, serial 00001102 |
| Resolution | 640×480 |
| Pixel pitch | 15 µm (not yet checked against the datasheet; everything below assumes it) |
| Lens | Computar M0814-MP2: 8 mm, f/1.4–f/16, made for 2/3" sensors (about 11 mm diagonal; ours is 12 mm, so the extreme corners may be a little dark) |
| Angle per pixel | 15 µm / 8 mm = 1.875 mrad; one pixel covers 1.9 mm per metre of distance |
| Field of view | 62° × 48° |
| A 0.3 m drone | 16 px at 10 m, 8 px at 20 m, 5 px at 30 m |
| Iris and focus on December 1 | not recorded. Recommended: f/2.8 outdoors (f/4 in bright sun), focus ring at ∞ |
| Biases | defaults, untouched: `bias_diff` 299, `bias_diff_off` 221, `bias_diff_on` 384, `bias_fo` 1477, `bias_hpf` 1448, `bias_pr` 1250, `bias_refr` 1500 |
| Hardware features | no event rate controller, no anti-flicker module (the HAL returns `None`); ROI and biases are available |
| SDK | OpenEB 5.2.0 built from source, CenturyArks plugin |
| Events | x, y `uint16`, p 0/1 (1 = ON), t `int64` µs. The HAL logs `Evt3 protocol violation detected: NonMonotonicTimeHigh`: in 368.7 M events from one session, 124 timestamps stepped back by up to 4,095 µs. The live demo sorts each chunk and lifts stragglers onto the previous chunk's end |
| Drone flown | not written down; the earlier docs name a DJI Mini 4K for the flight test. Prop diameter assumed about 120 mm, not measured |

Measured on the December 1 recordings (`experiments/silkyev/reference.json`, made by `python -m src.silkyev_reference`):

| Measure | Value |
|---|---|
| Outdoor sensor rate, median second | 150–370 events/s (a still outdoor scene makes almost nothing) |
| Outdoor sensor rate, 99th percentile second | 1.6–8.6 M events/s (drone or something else near the lens) |
| Background, windows with no CNN box | 0.001–0.031 events per pixel per second outdoors; 0.013 in a still room indoors |
| Hot pixels | the busiest 0.1% of pixels give 3–9% of background events, but 62% in 153055 (no calibration, no filter) |
| ON share | 0.55–0.59 outdoors with motion; 0.36 in the still room |
| Blade-pass peak | 300–312 Hz median (p10–p90 278–336 Hz); peak 12–28× the band median; 2,600–27,000 events per 32 px cell per 0.5 s (median), down to about 350 |
| Drone box density | events per box pixel per 0.5 s in CNN alarm boxes, by box side: the medians range 0.3–35 (16–32 px), 14–51 (32–64 px), 7–44 (64 px and up) across flights. Wide, because it depends on distance, motion and the box's fit |

`experiments/silkyev/clips/` holds 2 s raw clips as `.npz`, readable with numpy alone (`d = np.load(f); d["x"], d["y"], d["p"], d["t"]`, plus the live CSV rows inside the clip in `d["windows"]`):

| Clip | Events | What |
|---|---|---|
| `far_weak_151823` | 5,955 | 10 m flight: the weakest blade-pass peak (346 events in a 32 px cell, 296 Hz), no CNN box |
| `far_boxed_151823` | 16,207 | 10 m flight: a blade-pass peak inside a 20×17 px CNN box; GRU score −9.3 |
| `mid_alarm_144042` | 174,119 | a typical alarm window (12,891 events in the box) |
| `close_confirmed_153055` | 1,235,235 | the first confirmed window of the raw-view run, drone a few metres away |
| `background_151823` | 834 | first 2 s of the 10 m run, outdoor background |
| `still_room_112254` | 55,410 | 10 s of a still room indoors (sensor noise) |

The full recordings (`runs/live/<stamp>.raw` and `.mp4`) stay on Max's laptop: 4.5–252 MB each, too big for git.

## December 1 recordings

All CSVs are committed in `runs/live/` (one row per 0.5 s window at 0.25 s steps: box, events in box, GRU score, alarm, vote, track, timing, lag, skipped). Finder `cnn`, tracker `handoff`, GRU seed 0, threshold −0.138.

| Stamp | Setup | Length | GRU fired | Voted windows / tracks | Notes |
|---|---|---|---|---|---|
| 20261201-112033 | live, still room, before the GIL fix | 20 s | 0 | 0 / 0 | 9 windows at about 2 s each: the reader thread starved the loop |
| 20261201-112254 | live, still room, after the fix | 20 s | 0 | 0 / 0 | 78 windows, p95 22 ms |
| 20261201-112630 | live, hand waved at the lens | 30 s | 0 | 0 / 0 | 0.5–4.1 M events/s; no window more than 98 ms behind |
| 20261201-143621 | drone, `--denoise display` | 173 s | 44 | 33 / 12 | first confirmed tracks on our camera; detected close up |
| 20261201-144042 | drone, `--denoise off` | 116 s | 52 | 42 / 4 | blade-pass peak in 42 of 115 s |
| 20261201-144948 | `--denoise off` | 142 s | 1 | 0 / 0 | no blade-pass peak anywhere; what the drone did isn't recorded |
| 20261201-151823 | drone at about 10 m, in frame about 90% of the run | 140 s | 9 | 2 / 1 | peak in 31 s; CNN on it in 16, GRU fired in 2 |
| 20261201-153055 | `--denoise off`, no calibration | 231 s | 44 | 31 / 10 | all confirmations at 194–210 s, drone close; CNN boxed 108 of 921 windows |

Max reported being outdoors for the afternoon flights.

## What is in the repo for this

| File | Does |
|---|---|
| `src/data/silky_convert.py` | FRED → our camera: 3× integrate-and-fire downsampling, FRED's file layout, `--calibrate`, `--check` |
| `src/eval_silky.py` | the live pipeline on FRED as trained and as converted, with the project's hit rule; `--check` |
| `src/silkyev_reference.py` | made `experiments/silkyev/` from the `.raw` files (needs them and OpenEB; already run) |
| `experiments/silkyev/reference.json`, `clips/` | the measurements and clips above |
| `src/live_demo.py` | `Pipeline` is what `eval_silky` scores, so both see windows exactly as the live demo does |

## Step 0: set up

```
git fetch origin
git checkout demo-2026-11-30
git pull
python -m pip install -r requirements.txt          # numba is new
python -m src.data.silky_convert --check
python -m src.eval_silky --check
```

FRED must be at `data/FRED/<split>/<num>/<num>/` with `Event/events.npy` made by `python -m src.data.ecf_convert` (see the README). The CNN (`runs/fred-detector-phase3`) and GRU (`runs/phase3-2026-11-24/lr0.01/time_gru`) weights are in git. The `--check`s need no data; the second also runs the real pipeline on a synthetic recording.

## Step 1: convert FRED

The geometry is fixed: same 8 mm focal length, so the factor is the pitch ratio, 15 / 4.86 = 3.09, used as 3 (2.8% short; a non-integer factor gives uneven blocks). Output is 426×240 at our angular resolution. Its field of view, 42.5° × 24.7°, is a crop of ours, which is fine for a fully convolutional CNN.

Summing a 3×3 block's events would overcount: each small pixel fires on its own contrast crossings, so an edge gives up to 9× what one large pixel would, and a feature thinner than the block (a far drone's blades) more still. So each block integrates and fires, per polarity: it counts incoming events, emits one when the count reaches the threshold, and forgets its count after 5 ms without an event (`--leak-us`). Threshold 1 is plain binning.

1. **Pick the threshold** on a few training recordings with DJI Minis:
   ```
   python -m src.data.silky_convert --calibrate train/91 train/218 train/32 train/106
   ```
   It prints, for thresholds 1, 2, 3, 4, 6 and 9: events per drone-box pixel by box side, background rate, blade-pass peak ratio and ON share, beside our camera's values from `reference.json`. Take the threshold whose drone-box density and peak ratio sit closest to ours, mainly in the 16–32 and 32–64 px bins. Our numbers come from CNN alarm boxes and FRED's from labelled boxes, so expect an imperfect match: aim for the same order of magnitude, and note the choice and why in the results doc.
2. **Convert** the Phase 3 training recordings, and validation for measurement only:
   ```
   python -m src.data.silky_convert --threshold N --sequences phase3-train
   python -m src.data.silky_convert --threshold N --sequences phase3-val
   ```
   Output goes to `data/FRED_silky/tN/`, laid out like FRED, with box corners divided by 3 in `coordinates.txt` and a `silky.json` per recording.
3. **Check by eye:** render a few converted windows next to `experiments/silkyev/clips/far_boxed_151823.npz` and `mid_alarm_144042.npz` at the same accumulation time. Drones of similar pixel size should look alike in density and texture.

## Step 2: test the current models on converted FRED

```
python -m src.eval_silky --converted data/FRED_silky/tN --out runs/eval-silky/tN_train.json
python -m src.eval_silky --converted data/FRED_silky/tN --sequences phase3-val --out runs/eval-silky/tN_val.json
```

Each recording runs through the live `Pipeline` twice: `as_trained` (FRED's events, frames halved as the CNN was trained) and `silky` (converted events, frames at native 426×240, as the live demo builds them from our camera). Per window: CNN top box, GRU score, alarm, 3-of-4 vote; the box is on the drone when its IoU with the labelled swept box exceeds 0.1, and a drone window has the drone in at least 12 frames. Reported pooled and per drone class: drone windows, share boxed on the drone, share where the GRU also fired, share confirmed, false alarms per minute, median GRU score on the drone, median drone side in pixels.

Training recordings give optimistic absolute numbers (the models trained on them), but the drop from `as_trained` to `silky` is what this step is for.

Reading the result:
- **A big drop to `silky`, with low CNN box rates and very negative GRU scores like our camera's:** scale and density explain most of our misses, and converted FRED is a usable stand-in test for our camera. Retrain on it (step 3).
- **Little drop:** the gap is something else, such as sensor timing, noise or our scenes. Then compare event statistics (polarity, inter-event gaps inside boxes, blade-pass peaks) between converted FRED and the clips, and look at the GRU's inputs.

Record both JSONs (force-add them, `git add -f runs/eval-silky/*.json`) and a short summary in `docs/LIVE_DEMO_RESULTS_2026-11-30.md`.

## Other datasets

Convert each to 640×480-class pixels at 1.875 mrad, with the same output layout (`events.npy` with x, y, p, t and a FRED-style `coordinates.txt`), so `eval_silky` and the trainers read them unchanged. Each needs a small adapter for its own file format; the core is `silky_convert.integrate_fire(x, y, p, t, threshold, leak_us, factor, out_w, out_h)`.

| Dataset | Sensor and optics | Conversion | Use |
|---|---|---|---|
| FRED | EVK4 HD, IMX636, 1280×720, 4.86 µm, 8 mm | factor 3, done above | drones, including the DJI Mini 2 and 3 |
| [EV-UAV](https://github.com/ChenYichen9527/Ev-UAV) | DAVIS346, 346×260, 18.5 µm, lens not stated | lens unknown, so match by target size; the pixels are already coarser than ours, so don't upsample. Use at native resolution. Event-level labels → boxes | tiny drones (mean 7×5 px), outdoor clutter. Licence: no commercial use or modification without permission; check before using it for this project |
| [EV-Flying](https://arxiv.org/html/2506.04048v1) | Prophesee EVK2, 1280×720, lens not stated | if the lens is found, factor = (15 / pitch) × (their focal length / 8 mm); otherwise match by target size | birds and insects as negatives; licence not stated |
| [DSEC](https://dsec.ifi.uzh.ch/) | Prophesee Gen3.1, 640×480, our sensor generation | none | real noise and outdoor backgrounds from our kind of sensor; recorded from a moving car, no drones |
| NeRDD, F-UAV-D | 1280×720 | not worth it | large drones on clean backgrounds; indoor only |

Our camera's noise isn't added in the conversion yet. Once a threshold is chosen, compare converted background rates with `reference.json` and add Poisson noise at our rate (and a hot-pixel population like 153055's) if converted FRED comes out much cleaner.

## Step 3: retraining (set up, not started)

- **CNN detector:** training frames come from `src/data/fred_detection.py`, which halves FRED (`event_frame`, `SCALE = 2`). Write a sibling module for converted recordings that builds frames at native 426×240 with `src.event_kernels.count_frame`, instead of changing the shared one. Train as `src/train/event_detector.py` does, from the current weights or from scratch, on the Phase 3 training recordings only.
- **GRU:** packets are box-relative (`src/data/event_packets.py`), so resolution doesn't change their shape, but event counts and timing do. The training windows come from the Phase 1 CSVs in `experiments/csv/`, built on full-resolution boxes; regenerate them from the converted recordings with boxes divided by 3. Then fine-tune `time_gru` from its current weights, as was done for out-of-fold CNN boxes (`docs/FINDINGS.md`).
- **Our own recordings:** they are the real test. Hold whole sessions out. Labels can come from the blade-pass peaks (as in `silkyev_reference.prop_cells`) plus a check by eye on the MP4s; the far and fast parts will need hand labels. More flights are needed for a fair test: 10–15 minutes over 3+ sessions at 5–30 m (hovering and passes), plus about 10 minutes with no drone.
- **Report** per drone class and on held-out sessions, 5 seeds, mean ± std, paired, as in `docs/HANDOFF_to_max_2026-11-30.md`.

## Rules

- FRED's challenging (test) split stays closed. Never edit `experiments/phase3_sequences.json`.
- Don't change shared training code; add modules beside it.
- Choose nothing on FRED validation: the threshold comes from our recordings via `--calibrate`, and validation is measured once it is fixed.
- The `.raw`, `.mp4` and converted datasets stay out of git (`.gitignore` covers `data/` and `*.raw`).

## Open questions

- The 15 µm pitch is assumed; check the SilkyEvCam Gen3.1 datasheet. If it's different, the factor changes (pitch / 4.86).
- The iris and focus used on December 1 weren't noted; `python -m src.focus_check --target` sets the focus with a blinking target.
- The factor is 3, not 3.09, so converted drones are 2.8% bigger than ours at the same distance.
