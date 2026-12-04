# Live demo on our SilkyEvCam, November 30, 2026

Max, with Claude Code. Chris: this answers section 1 of `docs/HANDOFF_to_max_2026-11-30.md`.

`src/live_demo.py` runs on our camera. With a still scene it keeps up easily (about 20 ms per window against the 250 ms budget). When something moves near the lens the event rate jumps a thousandfold, and on November 30 the loop fell behind by up to 8.8 s. The December 1 changes (below) keep it within about half a second on the same recording, with the same alarms. It has not confirmed a drone yet: in four sessions the GRU fired on single windows but never 3 of 4.

## Setup

- Camera: SilkyEvCam Gen3.1, USB `VID_31F7&PID_0002`, firmware v03.09.00C, serial 00001102, 640×480. I haven't checked the 15 µm pixel pitch against the datasheet yet, so the bearings still assume it.
- Lens: Computar M0814-MP2, 8 mm, f/1.4–f/16, made for 2/3" sensors (about 11 mm diagonal; ours is 12 mm, so the extreme corners may be a little dark). Field of view 62° × 48°. One pixel covers 1.9 mm per metre of distance, so a 120 mm prop is 13 px across at 5 m and 6 px at 10 m. Focused at 3 m at f/1.4, everything from 1.5 m to infinity is sharp to within a pixel; each stop down halves the light. `python -m src.focus_check --target` sets the focus (below).
- SDK: OpenEB 5.2.0 built from source in `C:\dev_area\git\openeb`, with the CenturyArks plugin in `C:\Program Files\CenturyArks\plugins`.
- Python: the venv OpenEB was built against, `C:\dev_area\venv\openeb-env` (Python 3.12.10, torch 2.9.1+cu128, numpy 1.26.4, OpenCV 4.5.5). The system Python has no numpy.
- GPU: RTX 5060 laptop. The CNN runs on CUDA.

```
C:\dev_area\venv\openeb-env\Scripts\python.exe -m src.live_demo --source live --finder cnn --show-candidates
```

Your two untested camera calls work unchanged on OpenEB 5.2: `initiate_device("")` with `get_i_events_stream().log_raw_data(path)`, and `EventsIterator.from_device(device, delta_t=5000)`. Events arrive as x, y `uint16`, p 0/1, t `int64` µs. A 10 s test streamed 10.26 s of event time in 10.0 s of wall time.

## What changed in `src/live_demo.py`

- The GRU's count statistics now come from the 22 Phase 3 training CSVs in `experiments/csv/`, so startup needs no FRED events. They match the `count_mean`/`count_std` saved in the `runs/phase3-cfc-2026-11-25` bundles (7.447931, 2.316330) to 1e-6.
- Live mode reads the sensor size from the camera. `--width` and `--height` are gone.
- Timestamps are put back in order before anything uses them (details below). Out-of-order events gave negative packet gaps, and `log1p` turned those into NaN scores, which can never fire.
- Every live run writes `runs/live/<stamp>.raw`, `.csv` and `.mp4` under one stamp. The MP4 is the annotated view, encoded on its own thread and paced by event time, so it plays at real speed even when drawing falls behind. `--no-video` turns it off.
- `q`, `Esc`, Ctrl-C and the window's close button all stop cleanly and finalise the MP4. The CSV is line-buffered, so it can be read while running and survives a crash.
- Boxes are bright red. A confirmed track gets a 3 px box with a small margin and a `DRONE #n p=…` label on a black plate, and it goes dashed while coasting. Max asked for this: green was hard to see over the noise.
- `--show-candidates` draws the finder's box and GRU probability on every window: thin red, thicker with `FIRE` when the GRU is over threshold. It's for debugging without a drone, not for the IDEaS video.
- The window opens on top, since it was opening behind the terminal.
- Replays of `.raw` files draw at 30 fps of event time instead of wall time, so `--video` clips of fast replays aren't choppy.

The alarm logic (finder, GRU seed 0, threshold, 3-of-4 vote) and the tracker are unchanged.

## Runs

| Stamp | What | Data | Windows | ms per window, mean / p95 | Alarms | Voted |
|---|---|---|---|---|---|---|
| 20261130-210703 | headless check, still room | 15 s | 58 | 55 / 163 | 0 | 0 |
| 20261130-210827 | display, motion in view | 190 s | 759 | 41 / 119 | 2 | 0 |
| 20261130-211724 | display, `--show-candidates` | 62 s logged | 249 | | 4 | 0 |
| 20261130-212357 | red boxes, MP4 recording | 142 s | 569 | 44 / 77 | 4 | 0 |
| 20261130-212720 | replay of 212357 after the timestamp fix | 142 s | 569 | 47 / 89 | 4 | 0 |

The CNN finder and `handoff` tracker were used throughout, and all five CSVs are committed in `runs/live/`. The 211724 log stops at 62 s of a run that lasted about 4 minutes: the process had to be killed, and back then the CSV was block-buffered. Its four alarms scored p = 0.52, 0.58, 0.70 and 0.65. Replaying the `.raw` reproduces them exactly, as it should, since live mode processes every event in order.

## What we measured

### Event rate

Per second, from `20261130-210827.raw`: 3–7 thousand events/s with a still scene, and 3–16 million/s while something moved near the camera. The still-scene rate depends on the lighting: in 212357 the empty room gave 0.75 million events/s from about 137,000 pixels, with a 120 Hz peak about 1,000 times the spectrum's median in every second, which is mains lighting flickering at twice 60 Hz. 210703, in the same room 17 minutes earlier, had no 120 Hz peak. The 300 busiest pixels give only 1.4% of 212357's events, so hot pixels aren't the problem. Raw files grew at 5–20 MB/s during motion (855 MB for 142 s in 212357). The annotated MP4 compresses badly because of the noise: 740 MB for 142.6 s, about 5 MB/s.

### Why it falls behind

The 0.5 s window computation isn't the bottleneck: windows took about 20 ms while the loop was 8.2 s behind. The cost is per-chunk overhead, which grows with the event count. Profile of a full replay of 210827 with `--video` (143 s in total):

| Function | Time | Calls |
|---|---|---|
| `Pipeline.frame` (event images for the CNN and the display), including `clip` | 50 s | 5,043 |
| `VideoWriter.write` (now on its own thread) | 20 s | 2,766 |
| the `recent()` lambda, re-joining the chunk deque | 14 s | 9,231 |
| `gru_score` | 14 s | 487 |
| `draw` | 13 s | 2,766 |
| `astype` copies | 7 s | 179,244 |

On December 1 the frame building and most of `draw` moved to compiled code, and real-time runs started skipping stale windows (below). `gru_score` and the chunk joins are unchanged.

### Timestamps

The HAL logs `Evt3 protocol violation detected: NonMonotonicTimeHigh` at startup. In 368.7 million events from 210827, 124 timestamps stepped backwards by up to 4,095 µs. The fix sorts each chunk and lifts the rare event that falls before the previous chunk's end onto that end. 212357 had 1 NaN window; its replay after the fix had 0.

### Hot pixels

Calibration masked 115 and 129 pixels in a still room, but 66,542 and 174,741 when the scene moved during the first 10 s. Only Phase 1's grid uses the mask, so the CNN runs weren't affected, but anyone using `--finder phase1` needs an empty, still scene at startup.

### Quiet room

In the still room the CNN proposed the same 19×15 px box at about (33, 274) in nearly every window, about 66 events per window, probably a flickering or hot pixel cluster. The GRU rejected it every time (best p = 0.37, against a threshold of p = 0.47).

### Camera features

The Gen3.1 has no hardware event rate controller or anti-flicker module (the HAL returns `None` for both), so rate limiting has to happen in software. ROI and biases are available. Defaults: `bias_diff` 299, `bias_diff_off` 221, `bias_diff_on` 384, `bias_fo` 1477, `bias_hpf` 1448, `bias_pr` 1250, `bias_refr` 1500.

## December 1: lag, noise and frames

Three changes, in `src/live_demo.py` and the new `src/event_kernels.py` (numba, now in `requirements.txt`; `python -m src.event_kernels` checks the kernels against the numpy code they replace).

- Real-time sources (the camera, and `.raw` replays with `--speed 1`) are read and noise-filtered on their own thread. Each pass of the main loop takes everything that has arrived as one batch. When the next window is more than one hop behind the newest event, the stale windows are dropped, the 3-of-4 vote restarts, and the tracker takes one step on the newest events. The CSV's new `skipped` column counts the dropped windows. `--speed 0`, the default for `.raw`, still computes every window in order.
- `--denoise` filters noise: an event is kept only if one of its 8 neighbours fired in the last 5 ms. Noise and flicker give isolated events; moving edges fire neighbours together. The default, `display`, filters only the view and the display tracker, so alarms are unchanged. `all` also filters what the CNN and GRU see, which hasn't been validated.
- The CNN's frames and the view are built by compiled loops. The frame is identical to the old bincount version and costs 0.15 ms instead of 10.6 ms for 1,000 events.

Alarms are unchanged. Replaying 212357 at full speed, all 569 windows (box, event count, GRU score, alarm, vote) match both the old code and the 212720 replay. The replay took 49 s instead of 101 s, and windows averaged 27.5 ms instead of 46.4 ms.

Lag on 210827, the session that fell furthest behind, at real speed:

| Run | Windows more than 250 ms behind | Worst |
|---|---|---|
| live, November 30, old code with display | 188 of 759 | 8.8 s |
| replay, old code | 78 of 759 | 2.2 s |
| replay, new code | 5 of 758 | 0.56 s |

"Behind" is each window's result time minus its end in event time, relative to the run's freshest window, computed from the CSV's `wall_s` and `window_start_us`. The old-code replay feeds b760c3b the file at real speed; it draws at 30 fps of event time rather than wall time, which makes it look a little better than it did live. The new run skipped 1 window, and the 758 windows both runs computed are identical. On 212357 neither version fell more than 0.6 s behind at real speed, so it doesn't separate them.

The noise filter kept 21% of the events in 212357's empty-room seconds, 46.9% of the whole recording's 232 M events, and 90.0% of 210827's 368.7 M, which had no flicker and a lot of motion. The filtered view shrank 212357's MP4 from 740 MB to 572 MB.

On the camera, the first live run of the reader thread (20261201-112033, still room, 20 s) fell far behind: 9 windows at about 2 s each, 66 skipped. OpenEB's reader asks the HAL for the next buffer in a loop that never pauses, and the HAL's Python bindings never release the GIL, so the reader thread held it nearly all the time. Every time the main loop let go of it during a torch or numpy call, it waited up to Python's 5 ms switch interval to get it back. The replays didn't show this because their reader sleeps between chunks. `IdlePoll` in `src/live_demo.py` makes the camera reader sleep 1 ms while no buffer is waiting. The rerun (20261201-112254, same scene) gave 78 windows, p95 22 ms, lag p95 31 ms, none skipped. The first window took 463 ms (the first CUDA and GRU calls); after it, no window was more than 250 ms behind. The `.raw` it recorded replays normally.

With motion, display and MP4 (20261201-112630, 30 s, Max waving a hand at the lens): 0.5–4.1 M events/s for 28 s, and no window during the motion was more than 98 ms behind or was skipped. Windows took 59 ms at p95. The only lag over 250 ms and all 4 skipped windows came in the first second, with the room still: the first CUDA and GRU calls and opening the window cost about 0.6 s at startup. No alarms. The peak rate was a quarter of 210827's 16 M/s bursts, which only the replay above covers.

## December 1 afternoon: drone in front of the camera

| Stamp | `--denoise` | Length | GRU fired | Voted windows / tracks |
|---|---|---|---|---|
| 20261201-143621 | display (default) | 173 s | 44 | 33 / 12 |
| 20261201-144042 | off | 116 s | 52 | 42 / 4 |
| 20261201-144948 | off | 142 s | 1 | 0 / 0 |
| 20261201-151823 | display (default), drone at about 10 m | 140 s | 9 | 2 / 1 |
| 20261201-153055 | off, no calibration | 231 s | 44 | 31 / 10 |

These are the first confirmed tracks on our camera. The drone was easiest to detect close up and dropped out when it hovered. The filter isn't the cause: in the default mode the CNN and GRU see every event, as the replay comparison above shows. It does thin a far drone on screen, though: inside CNN boxes under 400 px² it kept a median 46% of the events, against 89% in larger boxes.

The camera sees the props. In 144042, 32×32 px patches showed a sharp peak at 280–320 Hz (two blades at about 150 revolutions/s) in 42 of 115 s, some with only 350 events in 0.5 s. The CNN boxed that patch in 36 of those seconds and the GRU fired in 15. 144948 had no such peak anywhere, so in that run the camera got no blade signal at all. The iris and focus settings for these runs weren't noted; `src/focus_check.py` is for fixing that. It shows the events with a sharpness score for the edges of a blinking target (Sobel gradient energy of the event counts, normalised by their mean count). `--check` confirms on a synthetic blinking checkerboard that the score falls steadily with blur (about 780 at σ = 0.5 px, 30 at 3 px) and barely changes with the blink's strength.

At about 10 m (151823), Max had the drone in frame for about 90% of the run, and it was confirmed once. Replaying every window: the CNN boxed something in 175 of 563, the GRU fired on 9, and the median GRU score was −8.2. The 280–330 Hz prop peak appeared in 31 of 140 s, some patches with only 250–650 events in 0.5 s. The CNN's box was on it in 16 of those seconds, and the GRU fired in 2, scoring the drone between −7 and −11 most of the time. So at this range the camera still sees the props, but the CNN often misses the drone and the GRU rejects it. Calibration wasn't the cause: the hot-pixel mask is only used by Phase 1's grid. Since December 1, `--finder cnn` skips calibration, so windows start at the first event instead of after 10 s of a still scene.

153055, the first run without calibration, shows the same pattern. All 31 confirmed windows came between 194 and 210 s of 231, with alarm boxes 26–41+ px across (median 41), so the drone was close. For the rest of the run the CNN boxed almost nothing: 108 boxes in 921 windows. The prop peak appeared in 29 seconds, the CNN boxed it in 28 and the GRU fired in 14. At range the first thing that fails is the CNN not proposing the drone at all.

The slowest window, 1.65 s at 182 s of 143621 (a 185×49 px box holding 145,859 events), takes 43 ms when replayed offline, with the same box and score. So something else held up the main loop live; I haven't found what. A typical alarm window takes 24.5 ms: the GRU 16.8 ms on the CPU, the CNN 5.3 ms on the GPU, building packets 2.1 ms. The detector runs at 4 Hz by design (one window every 0.25 s), not because of its speed.

Since December 3 the live demo runs the GRU on the GPU beside the CNN (`--gru-device cpu` puts it back; `Pipeline` itself still defaults to the CPU, so the evaluation scripts are unchanged). Replaying 144042 and 151823 every window both ways, with the Phase 3 models: the boxes are identical, GRU scores differ by at most 0.013 (mean 0.002) on a scale of about −11 to +15, and no alarm or vote changes in 1,105 windows; the closest score to the threshold was 0.034 away. A window the GRU scores takes 6.3 ms instead of 14.4 ms (144042) and 13.7 instead of 20.7 (151823).

With `--detector runs/silky-t1/thin-detector --gru runs/silky-t1/thin-gru` and `--blade log` (the defaults otherwise), the same check: identical boxes, scores within 0.007, no alarm or vote changed in 1,105 windows (closest score 0.128 from the threshold). The GRU call alone takes a median 1.8 ms on the GPU against 10–11 ms on the CPU (means 2.4–5.3 against 9.3–11.6). Whole windows, CPU → GPU: 20.4 → 16.2 ms mean on 144042 and 25.8 → 24.3 on 151823. The blade FFT is now the largest cost: on 151823 on the GPU, scored windows take 42 ms mean and 196 ms at p95 with it, 11 and 43 ms without (`--blade off`), and all windows 24.3 ms mean against 6.7.

The FFT itself wasn't the cost: on the six slowest windows (3.7–9.9 M events) it took 4–8 ms and the medians 1–3 ms, while counting the events took 130–500 ms, in about a dozen numpy passes (time bin, range checks, tile index, `bincount`, then `box_score` again for the CNN's box). Since December 3 the counting is one compiled pass (`_tile_counts`, `_box_counts` in `src/blade_detector.py`), and the 2×2 tile sums cover only cells with at least 100 events. The counts are integers either way, so every score is unchanged: on every window of 151823 and 144042 the cells, peaks, scores and box scores equal the numpy version's bit for bit (`--check` compares them too). Blade time per window, old → new: mean 10.9 → 1.6 ms and worst 421 → 55 ms on 151823; 7.7 → 1.2 and 87 → 26 ms on 144042. Full replays with the thin models and `--blade log`, GPU: no logged result changes (23 columns, including 80 blade and 69 box-FFT alarms); all windows 23.8 → 7.0 ms mean and 40 → 16 ms p95 on 151823 (scored windows 196 → 62 ms p95), and 15.1 → 5.3 ms mean on 144042. The worst window, 9.85 M events, still takes 239 ms; the blade's share of it is now 55 ms.

Most of the rest was the CNN's box read three times: its event count (43 ms), the GRU's mask and gathers and packets (35 + 95 ms), and the box FFT (22 ms), against 13 ms for the CNN and GRU themselves (2.87 M events in the box). `event_kernels.box_events` now selects the box's events once, in compiled code with numpy's own arithmetic, and hands them to the count, the packets (`bench_latency.gru_score_packets`) and the box FFT (`BladeDetector.box_score_times`). Replays of 144042 and 151823: no logged result changes (23 columns, 1,105 windows); windows with a box take 11.1 ms mean against 14.3 and 30 ms p95 against 62 on 151823, and the worst window 117 ms against 239. In that window: box selection 39 ms, packets 10, CNN and frames 8, GRU 1, blade cells 41, box FFT 4. Not inside the timed region, but in the loop: `recent()` copies the window's chunks into new arrays before every window, 47 ms there.

Since December 3 the loop keeps its recent events in `src/event_buffer.py`'s `EventBuffer`: one set of growing arrays that keeps and trims whole chunks exactly as the chunk deque did, so `recent(since)` returns the same events in the same order, as views instead of copies (0.01 ms against 48 ms for 10 M events; `python -m src.event_buffer` compares it with the deque on 12,200 queries while it grows, compacts and shrinks). Replays of 144042 and 151823: no logged result changes in 1,105 windows; on 151823 the time a window waits outside its timed work drops from 45.6 to 7.9 ms at worst (mean 0.7 → 0.0), and the worst lag from 162 to 103 ms.

## Converting training data to our camera

FRED was recorded through an 8 mm lens like ours, on 4.86 µm pixels against our 15 µm, and the CNN trained on it halved (1.22 mrad per pixel; ours is 1.875). So its drones look 1.54× bigger than ours at the same distance. `docs/HANDOFF_silkyev_dataset_2026-12-01.md` converts FRED (and other datasets) to our camera's scale with 3× integrate-and-fire downsampling, tests the current models on it, and sets up retraining. Our camera's specs, statistics measured on these recordings, and short raw clips are in `experiments/silkyev/`.

### Threshold: 1 (plain binning)

`python -m src.data.silky_convert --calibrate train/91 train/218 train/32 train/106`, December 1 (full output in `runs/eval-silky/calibrate.txt`). Events per drone-box pixel per 0.5 s:

| | 16–32 px | 32–64 px | Blade-pass peak ratio | Background, events/px/s |
|---|---|---|---|---|
| Our camera | 14.78 | 14.42 | 14.7 | 0.0136 |
| Threshold 1 | 9.35 | 11.41 | 12.3 | 3.77 |
| Threshold 2 | 4.07 | 5.06 | 11.9 | 1.42 |
| Threshold 9 | 0.60 | 0.82 | 10.2 | 0.24 |

Threshold 1 is closest on drone density and peak ratio, and every higher threshold moves further away, so the overcounting the handoff expected from summing 3×3 blocks doesn't show: plain binning already gives 63–79% of our density. Our densities come from CNN alarm boxes, which favour dense windows, so our true density is probably lower; that moves the match towards threshold 2 but not past it.

Background doesn't match at any threshold: converted FRED is 69–277× busier than our camera outdoors. The handoff planned to add Poisson noise if converted FRED came out cleaner; it came out far noisier, so no noise is added. The two background measures differ (FRED: every event outside the labelled boxes; ours: windows with no CNN box), but not by enough to explain a factor of 70. I haven't checked why; more background motion in FRED's scenes is a guess.

### The current models on converted FRED

`python -m src.eval_silky --converted data/FRED_silky/t1`, Phase 3 training (22 recordings) and validation (15). Results in `runs/eval-silky/t1_train.json` and `t1_val.json`.

| | Drone windows | Boxed on drone | GRU fired | Confirmed | False alarms/min | Median GRU score | Median drone side |
|---|---|---|---|---|---|---|---|
| Train, as trained | 8,760 | 0.875 | 0.712 | 0.619 | 7.6 | 4.37 | 114.7 px |
| Train, converted | 8,760 | 0.903 | 0.801 | 0.730 | 10.7 | 5.04 | 38.3 px |
| Val, as trained | 5,397 | 0.805 | 0.610 | 0.510 | 8.2 | 3.89 | 110.7 px |
| Val, converted | 5,397 | 0.915 | 0.775 | 0.682 | 9.5 | 4.73 | 37.0 px |

The models do better on converted FRED, not worse: confirmed drone windows on validation rise from 0.510 to 0.682, at 1.3 more false alarms per minute. The gain is in the two FPV classes (validation confirmed: Betafpv air75 0.100 to 0.437, DarwinFPV cineape20 0.231 to 0.510); the DJI Mini 2, Mini 3 and Tello change by less than 0.17. On our camera the CNN boxed something in 12–31% of windows at 10 m and the GRU scored the drone −7 to −11. Converted FRED doesn't reproduce that.

So by the handoff's own rule this is the "little drop" case: scale and density, as converted here, don't explain our misses. One limit on that conclusion: converted FRED's drones are mostly 23–64 px across (median 37–38), while our drone at 10 m is about 16 px. These results say nothing about drones under 20 px, and that is where our misses are. The next measurement is the same comparison binned by drone side, and the event statistics (polarity, gaps between events inside boxes, blade-pass peaks) of converted FRED against `experiments/silkyev/clips/`.

### By drone size

`python -m src.eval_silky_sizes --converted data/FRED_silky/t1` (and `--sequences phase3-val`): the same scoring, with drone windows binned by the drone's side in our camera's pixels (FRED sides divided by 3 for the as-trained condition). Results in `runs/eval-silky/t1_sizes_train.json` and `t1_sizes_val.json`. Validation, converted:

| Drone side on our camera | Drone windows | Boxed on drone | GRU fired | Confirmed | Median GRU score |
|---|---|---|---|---|---|
| under 10 px | 47 | 0.872 | 0.745 | 0.723 | 11.49 |
| 10–20 px | 910 | 0.912 | 0.841 | 0.794 | 7.76 |
| 20–32 px | 1,271 | 0.948 | 0.866 | 0.795 | 6.15 |
| 32–64 px | 1,947 | 0.952 | 0.850 | 0.761 | 4.86 |
| 64 px and up | 1,222 | 0.826 | 0.511 | 0.356 | 1.44 |

Drones 10–20 px across, the size of ours at 10 m, are boxed in 91% of windows and scored +7.8 by the GRU. On our camera, at that size, the CNN boxed something in 12–31% of windows and the GRU scored the drone −7 to −11. So drone size doesn't explain our misses either. Under 10 px there are too few windows to say (47 in validation; on training recordings converted confirmation falls to 0.270 over 89 windows). The weak bin is the largest drones: converting raises their validation confirmation from 0.070 to 0.356, because the CNN, trained on halved frames, rarely saw drones that big.

The gap between FRED and our camera is somewhere the conversion doesn't model: background (ours is at least 69× quieter), sensor timing and noise (Gen3 against IMX636), the drone, or our scenes. Retraining on converted FRED alone is unlikely to close it. The next step is the handoff's "little drop" branch: compare event statistics inside 10–20 px converted FRED drone boxes with `experiments/silkyev/clips/far_boxed_151823.npz` (GRU score −9.3), starting with the GRU's own inputs: packet gaps, ON share and event count.

### What the GRU sees: our far drone gives a sixth of the events

`python -m src.compare_gru_inputs --converted data/FRED_silky/t1` (results in `runs/eval-silky/gru_inputs_t1.json`) measures the GRU's inputs inside the CNN box: converted FRED validation windows with a 10–20 px drone and the box on it (830 windows), against every boxed window of our clips. Recomputed scores match the live CSVs to within 0.004, except one `far_boxed` window off by 0.65.

| | Windows | Events in box | Per box pixel | ON share | Events per packet | Packet ON share spread | Gap CV | Longest gap | GRU score |
|---|---|---|---|---|---|---|---|---|---|
| Converted FRED, 10–20 px | 830 | 9,870 | 29 | 0.477 | 20 | 0.18 | 0.38 | 2.5 ms | +7.76 |
| `far_boxed_151823` (10 m) | 5 | 1,600 | 4.4 | 0.462 | 4 | 0.43 | 3.87 | 90 ms | −5.99 |
| `far_weak_151823` | 1 | 1,080 | 3.7 | 0.478 | 3 | 0.44 | 2.29 | 45 ms | −8.36 |
| `mid_alarm_144042` | 6 | 11,400 | 11.1 | 0.580 | 23 | 0.27 | 0.89 | 7.5 ms | +0.57 |
| `close_confirmed_153055` | 6 | 87,900 | 43.5 | 0.620 | 176 | 0.14 | 0.22 | 1.6 ms | +2.00 |

At the same size on our camera, our far drone gives 4.4 events per box pixel in 0.5 s, against 29 for a converted FRED drone: 15%. ON share is the same. With a sixth of the events, the GRU's packets hold 4 events instead of 20, so each packet's ON share swings between 0 and 1, and the gaps run up to 90 ms instead of 2.5. (The calibration's density comparison pointed the other way because ours came from CNN alarm boxes, mostly close drones, and FRED's from labelled boxes swept over 0.5 s.)

Changing one input at a time on our far clip, to converted FRED's level:

| Change to `far_boxed_151823` | Median GRU score |
|---|---|
| none | −5.99 |
| add uniform background at converted FRED's rate (3.77 events/px/s) | −6.02 |
| redraw polarities at FRED's ON share | −2.25 |
| repeat every event to FRED's density (jittered ±1 ms) | −8.14 |

Adding background makes the gaps regular (CV 0.90, longest 7.5 ms) and changes nothing, so background isn't the cause. Duplicated events don't help either, because copies share their polarity and keep the packets' swings. Redrawing polarities helps most because it flattens those swings.

The reverse test is the clearest. Thinning converted FRED's 10–20 px drone-box events at random:

| Events kept | Median GRU score | GRU fires |
|---|---|---|
| 100% | +7.76 | 92% |
| 50% | +3.24 | 81% |
| 25% | +0.79 | 61% |
| 15% (our far drone's yield) | −0.50 | 45% |
| 10% | −1.39 | 33% |

At our yield the GRU fires on half the drones it caught at full density. Event yield explains much of the miss, not all: thinned FRED scores −0.5, our far drone −6 to −8. The rest probably sits in timing, since random thinning keeps FRED's events evenly spread while ours arrive in bursts with silences up to 90 ms. These are 6 windows from one flight, so the size of the remaining gap is uncertain. The CNN's box rate under thinning isn't tested yet.

What this means:
- **Retraining:** train both models with event thinning (keep a random 10–100% of each window's events), on top of the converted data, so they learn sparse drones. Converted data alone at threshold 1 won't do it. The existing `--drop-augment` drops whole packets after they're built, which doesn't make packets smaller.
- **On the camera:** raise the yield. Iris and focus on December 1 weren't recorded, and a soft focus or small aperture cuts events from a small target. The biases are defaults; a lower contrast threshold (`bias_diff_on`/`bias_diff_off` closer to `bias_diff`) gives more events per drone and more noise, and our background is quiet enough to afford some.

### Bursty thinning: timing isn't the rest of the gap, December 3

`python -m src.bursty_thin` (training recordings only; results in `runs/eval-silky/bursty_thin.json`): 600 converted FRED training windows from 18 recordings with a 10–20 px drone and the live CNN's box on it, scored by the live GRU. Each keeps 15% of its box events, either at random or in bursts. In the bursty version, time alternates between on stretches (events kept) and silent off stretches. The burst lengths were chosen to match our far clip's gap statistics, before looking at any score: on 160 ms, off 90 ms.

| | Per box pixel | Events per packet | Packet ON share spread | Gap CV | Longest gap | Busy 5 ms bins | GRU score | GRU fires |
|---|---|---|---|---|---|---|---|---|
| As recorded | 27.1 | 19 | 0.16 | 0.34 | 2.3 ms | 100% | +4.63 | 89% |
| Random, 15% | 4.0 | 3 | 0.28 | 0.60 | 4.5 ms | 100% | −0.45 | 44% |
| Bursty, 15% | 3.5 | 3 | 0.30 | 4.06 | 96 ms | 66% | −1.08 | 37% |
| `far_boxed_151823` | 4.4 | 4 | 0.43 | 3.87 | 90 ms | 87% | −5.99 | 0% |

With the yield and the gap pattern both matched, FRED drones score −1.1, not −6. Bursts cost 0.6 of score over random thinning, so timing is a small part of the remaining gap. The input that still differs is the packet ON share spread: 0.43 in our boxes against 0.30. A packet of 3–4 events with independent polarities at an ON share of 0.46 has a spread of about 0.25, so our packets are close to all-ON or all-OFF: our events come in runs of one polarity. That fits the earlier test on our clip, where redrawing the polarities at random was the one change that moved the score a lot (−6.0 to −2.25). Polarity runs are the next suspect.

`python -m src.polarity_runs` (same 600 training windows; `runs/eval-silky/polarity_runs.json`): after thinning, each window's polarities in time order are replaced by alternating ON and OFF runs, keeping its ON share. The mean run length was chosen by matching the packet ON share spread to our clip's 0.43, before any score: L = 8 events (spread 0.42).

| 15% of the events, kept | Packet ON share spread | GRU score | GRU fires |
|---|---|---|---|
| at random | 0.29 | −0.51 | 43% |
| at random, polarity runs | 0.43 | −2.14 | 18% |
| in bursts | 0.30 | −0.74 | 40% |
| in bursts, polarity runs | 0.44 | −2.80 | 14% |
| `far_boxed_151823` | 0.43 | −5.99 | 0% |

(The bursty row reads −0.74 here and −1.08 in the table above: different random draws for the same setting, so read about ±0.3 as noise.)

How much of the drop from FRED's +4.6 to our −6.0 each difference accounts for, matched one at a time on the inputs:
- **events per pixel**, 15% of FRED's: about −5.1 (+4.6 → −0.5);
- **polarity runs**: about −1.6 to −2.1;
- **bursty timing**: about −0.2 to −0.6;
- **left unexplained**: about −3.

So yield is the main cause, polarity runs the second, and timing a minor third, with about −3 still unexplained. Our side rests on 5 windows from one flight, so the size of that remainder is uncertain. Why our sensor gives runs of one polarity isn't known. One guess: a high-contrast edge crossing a pixel fires several events of the same polarity in a row. FRED's IMX636 may do it less, or binning 3×3 pixels may mix it out.

For training: thinning plus polarity runs plus bursts, as augmentation, makes FRED windows look like ours on every input measured here. Whether a GRU trained that way scores our far drone positively is the test, and it should be scored on our own footage, not on validation.

### Fine-tuning with thinned events, December 2

Four fine-tunes on converted FRED (threshold 1), Phase 3 training recordings, seeds 0–4, all settings fixed before any result (module docstrings):
- `src/train/thin_gru.py`: `time_gru` from its Phase 3 weights, 10 epochs at 0.001. Each window is packetised 4 times, once as recorded and 3 times with events kept at a rate drawn from U(0.1, 1); each epoch shows one version at random. → `runs/silky-t1/thin-gru`
- `src/train/thin_detector.py`: the CNN from `runs/fred-detector-phase3`, 4 epochs at 0.0001, frames thinned the same way (for count frames, a binomial draw per pixel). → `runs/silky-t1/thin-detector`
- Control arms, `--versions 1`: the same fine-tunes, never thinned. They separate thinning from adapting to converted data. → `runs/silky-t1/control-gru`, `control-detector`

Validation (15 recordings), as recorded and with events thinned to 15%, mean of 5 seeds; the last column is thinned minus control, paired by seed:

| | Start | Control | Thinned | Thinned − control |
|---|---|---|---|---|
| CNN AP50, as recorded | 0.193 | 0.785 | 0.754 | −0.031 ± 0.003 (0/5 higher) |
| CNN AP50, thinned to 15% | 0.452 | 0.630 | 0.731 | +0.101 ± 0.019 (5/5) |
| GRU AUC, as recorded | 0.979 | 0.985 | 0.982 | −0.003 ± 0.001 (0/5) |
| GRU AUC, thinned to 15% | 0.883 | 0.880 | 0.930 | +0.050 ± 0.010 (5/5) |
| GRU recall, thinned to 15% | 0.386 | 0.471 | 0.507 | +0.036 ± 0.021 (5/5) |
| GRU false alarms/min, as recorded | 11.0 | 13.3 | 10.0 | −3.3 ± 1.2 (5/5 fewer) |
| GRU false alarms/min, thinned to 15% | 2.4 | 3.5 | 1.9 | −1.6 ± 0.5 (5/5 fewer) |

Most of the CNN's gain is the move to converted frames: the control alone takes AP50 from 0.193 to 0.785. The starting CNN never saw 428×240 frames in which each pixel sums 9 FRED pixels. Thinning then adds 0.101 AP50 on sparse frames for 0.031 on full ones. The GRU gains only from thinning: AUC on sparse windows rises by 0.050 over the control, with fewer false alarms in every seed. GRU recall on sparse windows stays at about half, because the threshold is set on training negatives as recorded.

On our clips (`python -m src.score_clips`, seed 0 of each, `runs/eval-silky/clips_thin.json`), with thinned CNN and GRU together:
- `far_boxed_151823`: boxed in 4 of 6 windows (live: 5), on the drone, scores −6.0 to −11.7 (live −3.7 to −9.7). Still no alarm.
- `far_weak_151823`: boxed in 3 windows instead of 1; scores −3.8 to −10.2. No alarm.
- `close_confirmed_153055`: all 6 windows alarm, as live. `mid_alarm_144042`: 3 of 6, as live.
- `still_room_112254`: no alarms. Noise boxes score −1.8 to −5.0 against a threshold of +0.86 (live: −3.3 to −9.2 against −0.14).

So thinning fixes what it targets on FRED and doesn't yet catch our far drone. That fits the earlier finding: thinned FRED drones scored −0.5 and our far drone −6 to −8, and random thinning leaves FRED's events evenly spread, while ours arrive in bursts with silences up to 90 ms. What's left is on the camera (more events per drone) and in our own data: labelled far-drone windows from our camera to fine-tune on, which the flight plan in the handoff calls for.

The live demo can run these weights: `--gru runs/silky-t1/thin-gru --detector runs/silky-t1/thin-detector`, which also uses the GRU's own threshold (+0.86). Live runs now also take `--bias NAME=VALUE` (set before streaming and read back, refused if the camera reports a different value), `--iris` and `--focus`, and write them all to `runs/live/<stamp>.json`. The bias code is tested against a stand-in camera only: OpenEB isn't installed on this machine.

### Blade-frequency detector, December 2

`src/blade_detector.py`: per 0.5 s window, 32 px cells at 16 px steps over the whole frame, the FFT of each cell's event count in 0.5 ms bins; score = highest peak in 150–1000 Hz over the band's median. Peaks within 4 Hz of a multiple of 120 Hz (mains flicker) are skipped, and so is a cell whose peak held within 2 Hz over the previous 0.5–2 s (a steady lamp, fan or motor; a drone's blade rate drifts). The threshold is fitted on converted FRED training at 1 false alarm per minute.

Fitting needed two corrections, both found on training recordings. In the two-drone recordings (train/211, 213, 215) the high "background" cells sit 50–90 px from the labelled drone at 300–346 Hz: a second drone, or a drone's shadow, that isn't labelled in those windows. Those recordings are left out of the fit, and every recording's first second is skipped (a 366 Hz burst at the start of several). The fit on all recordings gave a threshold of 58; on single-drone recordings it gives 21.4 (`runs/blade/t1.json`).

| | Converted FRED validation | Our clips |
|---|---|---|
| Drone windows detected (cell on the drone, score > 21.4) | 6.1% (10–20 px: 6.3%) | close drone 29–72: all; mid-range 22–52: most; far drone 7–12: none |
| False alarms | 1.9 per minute | still room: best cell 4 at most; outdoor background: no cell reaches 100 events |
| Drone cells, median score | about 13 | far drone 7–12 |

Searching the whole frame is what makes it weak. Each window compares about 360 cells, so the best background cell is the maximum of 360 draws: on FRED its 99th percentile is 16, above the median drone cell. Phase 1 scored the FFT inside a given box and reached AUC 0.93 on FRED. The detector runs in the live demo as `--blade log` (default: score, frequency and cell written to the CSV, cell drawn in light blue when over threshold) or `--blade alarm` (GRU alarm OR blade alarm feeds the 3-of-4 vote and the tracker), at about 39 ms per window in total.

The next version should score the FFT inside the CNN's box, which removes the 360-way search: on `far_boxed_151823` the CNN boxes the drone, the GRU scores it −6 to −12, and the blade score there is 7–12 against noise at about 4. A box-level threshold has to be fitted on the CNN's background boxes, and checked on our own drone-free outdoor recordings, which we don't have yet.

### Blade FFT inside the CNN's box

`src/blade_box.py`: the same FFT on every event inside the CNN's box (one signal, no search over cells). The box threshold is fitted on converted FRED single-drone training recordings, from the CNN's boxes that sit on no labelled drone, at 1 false alarm per minute: 15.9 with the live CNN (`runs/blade/box_t1_live.json`), 15.6 with the thinned one (`box_t1_thin.json`). Background boxes score 3.1 at the median, 5.2 at the 90th percentile and 20.5 at the 99th.

Validation, live models (CNN boxes the drone in 91.5% of drone windows), share of drone windows where the box is on the drone and the alarm fires:

| Drone side on our camera | Windows | GRU | Box FFT | Either |
|---|---|---|---|---|
| under 10 px | 47 | 0.745 | 0.426 | 0.851 |
| 10–20 px | 910 | 0.841 | 0.171 | 0.855 |
| 20–32 px | 1,271 | 0.866 | 0.077 | 0.869 |
| 32–64 px | 1,947 | 0.850 | 0.078 | 0.853 |
| 64 px and up | 1,222 | 0.512 | 0.038 | 0.512 |
| all, false alarms/min | | 9.5 | 0.9 | 10.1 |

The box FFT is strongest on the smallest drones (43% under 10 px) and weak on large ones, whose box takes in the body's motion as well as the blades. By class it fires on DJI Mini 2 and Mini 3 (20%), Tello (7%), and almost never on the two FPV quads, whose blade rate runs up to 980 Hz at the top of the band. On FRED it adds little to the GRU: confirmed drone windows go from 0.682 to 0.690. The thinned models give the same picture.

On our clips (box FFT on the CNN's boxes):

| Clip | Box FFT scores |
|---|---|
| `still_room_112254` (38 noise boxes) | median 3.1, max 4.4 |
| `far_weak_151823` | 3.4–4.9 |
| `far_boxed_151823` (10 m) | 5.0–10.8, median 6.0 |
| `mid_alarm_144042` | 6.5–42.6 |
| `close_confirmed_153055` | 13.4–56.0 |

At FRED's threshold (15.9) the box FFT doesn't fire on our far drone. On our own data the far drone (5–11) sits just above indoor noise (at most 4.4), but FRED's background boxes pass 5.2 in 10% of windows, so a threshold near 5 is only usable if our outdoor background boxes score like the still room. That needs drone-free outdoor recordings from our camera, which we don't have. The live demo logs `box_fft`, `box_fft_hz` and `box_fft_alarm` every window; `--blade alarm` uses the box threshold fitted for the `--detector` in use and refuses one fitted on another CNN's boxes.

Is it worth its time? On our flights, December 3 (thin models, box threshold 15.6, `--blade log` replays of 144042 and 151823, no labels): the box FFT fired in 28 windows where the GRU didn't, and 24 of them peaked at 278–336 Hz, our drone's blade-pass range, in boxes the GRU scored as low as −11.8. Counting those alarms in the 3-of-4 vote (`--blade alarm`) would raise confirmed windows from 1 to 10 on the 10 m flight and from 41 to 53 on 144042. That is the opposite of FRED, where it adds 0.8 points of confirmed recall (68.2% → 69.0%) for 0.65 more false alarms per minute, and nothing on top of E18. Its time no longer matters: after the compiled counting, the blade adds 1.5 ms per window on average (median 0.6, p95 4.6) and 35 ms on the busiest window, against `--blade off`. The open question is its false alarms on our camera, which need the drone-free outdoor recordings of December 4 before `--blade alarm` becomes the default. The whole-frame search never feeds the alarm (only the box FFT does) and is most of the blade's remaining cost: 41 of 45 ms on the busiest window.

### Sequential test in place of the 3-of-4 vote

`src/sequential.py`: each window adds evidence, log P(window | drone) / P(window | background), learned as 20-bin histograms of the GRU score and the box FFT score (plus one term for "no box"), each clipped to ±4. The evidence goes into a running total per track, floored at 0. A box joins the track whose last box it overlaps or whose centre is within one box side; the window alarms when its track's total passes h. Fitted on converted FRED single-drone training rows, with h set to match the vote's training false-alarm rate, so validation compares recall at an equal false-alarm rate.

A first version kept one total for the whole view and was worse than the vote at any h: once a drone had raised the total, every window whose box strayed off the drone alarmed too.

Validation, single-drone recordings, share of drone windows confirmed with the box on the drone:

| | Live models: vote | Live: sequential | Thinned models: vote | Thinned: sequential |
|---|---|---|---|---|
| False alarms/min | 4.3 | 4.1 | 5.4 | 5.1 |
| All sizes | 0.693 | 0.541 | 0.679 | 0.619 |
| under 10 px (47 windows) | 0.723 | 0.872 | 0.745 | 0.872 |
| 10–20 px | 0.795 | 0.801 | 0.789 | 0.834 |
| 20–32 px | 0.795 | 0.645 | 0.781 | 0.705 |
| 32–64 px | 0.761 | 0.493 | 0.754 | 0.658 |
| 64 px and up | 0.356 | 0.163 | 0.347 | 0.245 |

At equal false alarms the sequential test confirms more of the drones under 20 px and fewer of the large ones; overall the vote wins on FRED. It doesn't help our far clips: every far-drone window gives negative evidence (−1.0 to −2.7 with the live models, −1.3 to −2.7 thinned), because by FRED's histograms a GRU score near −6 with a box FFT near 6 is what background looks like. Evidence can't add up from negative terms. The histograms have to come from our camera's own drone and drone-free windows. The live demo takes `--confirm sequential` (default `vote`); it needs `--blade` on and refuses a fit made for another CNN or GRU.

#### Rebuilt along E18's lines, December 3

Chris tested the same idea overnight as E18 (`docs/RESULTS_overnight_2026-12-03.md`, on unconverted FRED) and found two flaws in the histogram version (`docs/NOTE_to_max_sequential_2026-12-03.md`): the tables compress the GRU, so h has to be 24.5 and a drone needs about 14 windows; and a track that didn't get the window's box took the "no box" term, so one stray box set the drone's track back. `src/sequential.py --method e18` now follows E18:
- evidence = clip(GRU score − θ, ±4);
- a box joins the nearest track within 21.3 px × lag (Chris's 64 full-resolution FRED pixels at our angular scale), and only that track changes;
- a track ends after 2 windows without a box, with no penalty.

`e18+fft` adds the box FFT's histogram term. h is matched on training to the vote's false-alarm rate, as before (`runs/sequential/{live,thin}_e18*.json`).

Validation, single-drone recordings:

| | Live: vote | Live: e18 | Live: e18+fft | Thinned: vote | Thinned: e18 | Thinned: e18+fft |
|---|---|---|---|---|---|---|
| h | | 2.65 | 2.20 | | 3.75 | 3.30 |
| Confirmed on drone | 0.693 | **0.756** | 0.756 | 0.679 | **0.730** | 0.712 |
| False alarms/min | 4.3 | 5.0 | 5.2 | 5.4 | 5.9 | 5.7 |
| under 10 px | 0.723 | 0.851 | 0.851 | 0.745 | 0.872 | 0.872 |
| 10–20 px | 0.795 | 0.893 | 0.889 | 0.789 | 0.893 | 0.878 |
| 20–32 px | 0.795 | 0.891 | 0.880 | 0.781 | 0.870 | 0.843 |
| 32–64 px | 0.761 | 0.808 | 0.810 | 0.754 | 0.792 | 0.767 |
| 64 px and up | 0.356 | 0.379 | 0.386 | 0.347 | 0.330 | 0.322 |

- **E18 beats the vote at every size but the largest:** +6.3 points with the live models and +5.1 with the thinned ones. That is about Chris's +4.9 on unconverted FRED.
- **False alarms rise a little on validation:** h was matched on training. At the lowest h whose validation rate is at or under the vote's (live models, h = 3.5), E18 still confirms 0.732 against 0.693, at 4.2 false alarms per minute. For the thinned models the h grid (0.5 steps) jumps from above the vote's rate to 3.7 per minute, so that check is inconclusive there.
- **The box FFT adds nothing on top:** equal or lower recall, about as many false alarms.

On our clips (live models, E18):
- still room: no alarm in 38 windows.
- mid-range: alarms in 3 of 6 windows (the vote: 3).
- close drone: 4 of 6. The vote alarms in all 6; E18 restarts the track twice when the box centre jumps more than 21 px between windows.
- far drone: no alarm. Every boxed window adds −3.5 to −4, because the GRU scores it far below θ.

E18 is a better alarm rule on FRED, and it doesn't fix our far drone: that still needs the GRU to score it positively. `src.live_demo --confirm sequential` now uses the E18 fit for the CNN in use; the default stays `vote`.

### Blade frequency as a second GRU output

`src/train/freq_gru.py`: the thinned GRU fine-tune (same data, thinning, schedule and seeds as `thin-gru`, its control) with a second output, the blade-pass frequency. The labels come free from Phase 1's FFT of each window's box: drone windows with peak prominence 8 or more and a peak in 150–1000 Hz, 9.0% of training windows (34% of drone windows), median 324 Hz. Loss = BCE + 1 × smooth L1 on standardised log Hz. → `runs/silky-t1/freq-gru` (`seed_N.pt` loads in the live demo unchanged).

Validation, against `thin-gru`, paired by seed:

| | thin-gru | freq-gru | Difference |
|---|---|---|---|
| AUC, as recorded | 0.982 | 0.982 | +0.000 ± 0.003 (2/5 higher) |
| AUC, thinned to 15% | 0.930 | 0.929 | −0.002 ± 0.006 (2/5) |
| Recall, thinned to 15% | 0.507 | 0.479 | −0.028 ± 0.009 (0/5) |
| False alarms/min, as recorded | 10.0 | 8.9 | −1.1 ± 0.6 (5/5 fewer) |
| False alarms/min, thinned | 1.9 | 1.5 | −0.3 ± 0.3 (4/5 fewer) |

Frequency error on labelled validation windows: median 6.8% as recorded (65% within 10%), 12.1% thinned to 15% (43% within 10%).

The second output doesn't make the GRU a better detector: AUC is unchanged, and it trades 2.8 points of thinned recall for fewer false alarms. It does learn the rotor rhythm. On our far clip, seed 0 predicts 308–336 Hz for the drone (the FFT of the same box: 280–368 Hz; our drone's blade-pass range: 278–336), while its drone output still scores −6 to −11. So the GRU's hidden state carries the right frequency for our far drone, and its drone/background readout ignores it. On the close clip it predicts 432–478 Hz against the FFT's 292–322, about 50% high, at a density it didn't train on. A frequency that agrees between the GRU and the FFT could be its own piece of evidence for the sequential test; that isn't built.

### Training data on converted FRED

`src/data/silky_training.py` points the shared loaders at a converted root without changing them: 426×240 sensor, Phase 1's pixel settings divided by 3, CSVs in `experiments/csv_silky/t1/`, caches in `runs/silky-cache/t1/`, CNN frames at native resolution padded to 428 wide for the model's stride of 4. `python -m src.data.silky_training build --converted data/FRED_silky/t1` builds the GRU windows and CNN frames for Phase 3 training and validation; `detector` and `packets` run `src/train/event_detector.py` and `src/train/packets.py` on them unchanged. Built December 1 at threshold 1: training 40,314 GRU windows (10,629 drone) and 10,537 CNN frames with 13,052 boxes; validation 21,114 windows (5,370 drone) and 6,860 frames with 6,925 boxes. The window counts equal the FRED CSVs' exactly, as they should, since the same drones are annotated at the same times. Fine-tuning from the current weights isn't written yet: the existing fine-tune (`src/finder_fusion.py train --arm finetune`) trains on out-of-fold CNN boxes, not on these windows.

## Not done yet

- Set the focus and iris with `python -m src.focus_check --target`, with the target at flying distance, and write the settings here.
- Find what stalled the main loop for 1.65 s in 143621.
- Test a 300 Hz blade-frequency detector. In 151823 the prop peak marked the drone in 31 seconds, while the CNN and GRU confirmed it in 2 windows; in 144042 the CNN didn't box the prop signal in 6 of the 42 seconds that had one. The same peaks could label our own recordings for fine-tuning the CNN and GRU on this camera.

- A flight test: the Mini 4K outdoors at 5–10 m against sky, with the view empty for the first 10 s.
- `--cnn-upscale` and `--cell-px` are still unchosen. `--cnn-upscale` above 1 crashed on camera frames until December 1: it enlarged the polarity and height axes instead of height and width. Fixed, it doesn't help on these flights. Replaying 144042 at 2×, the CNN boxes something in 366 of 462 windows instead of 172, but the median box shrinks from 569 to 65 px² (specks about 8 px across, which look drone-sized once enlarged), and confirmed windows drop from 42 to 39. With the recording shrunk to half size and half its events dropped, a rough stand-in for twice the distance, 1× confirmed 56 windows and 2× 41. A 2× window takes 25 ms against 12 ms. On the 10 m flight (20261201-151823, below) 2× confirmed no track against 1 at 1×.
- `--denoise all`: check on FRED training recordings that the filter keeps drone events, and count how many alarms it changes on our recordings. It may help: in 212357 a 40×30 box collects about 1,500 noise events in 0.5 s, about as many as a typical training drone produces.
- Indoors, turn off flickering lights or test by daylight. Bias tuning (higher contrast thresholds) would cut noise but also sensitivity to a small drone, so it belongs on the flight test.
- `gru_score` costs up to 72 ms when the CNN boxes a large moving object; it's still on the CPU.
- The pixel pitch check against the datasheet.

The `.raw` and `.mp4` files are too big for git (GitHub refuses files over 100 MB) and stay on Max's laptop in `runs/live/`.
