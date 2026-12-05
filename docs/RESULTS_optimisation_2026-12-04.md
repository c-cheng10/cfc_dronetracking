# The `optimisation` branch, December 3–4, 2026: what changed and what it showed

Max with Claude Code. The branch starts at `max` (3fb2922) and holds everything there plus the work below; `max`'s next commit (0a61fd2) was merged in at 36c914d. This doc gathers it in one place. The longer write-ups are `docs/LIVE_DEMO_RESULTS_2026-11-30.md` (speed and blade numbers, sections from "Since December 3") and `docs/HANDOFF_2026-12-04.md` (the recording session).

## In short

- **The live pipeline is about 4× faster per window, with identical results.** Four changes, each checked by replaying our December 1 flights and comparing every logged result: the GRU on the GPU; the blade FFT's counting compiled; the CNN box's events picked out once; and an event buffer in place of a copy per window. On the 10 m flight (20261201-151823): all windows 23.8 → 5.4 ms mean, windows with a box 196 → about 30 ms at p95, worst window 728 → 103 ms.
- **The blade FFT now costs 1.5 ms per window on average.** On FRED it barely helps. On our flights the box FFT fired where the GRU didn't, mostly at our drone's blade rate. Turning it into an alarm waits for our false-alarm rate.
- **The first live test with the new code fell behind** (135 ms per window, lag up to 1.7 s). The laptop was on battery and the scene averaged 5.7 M events/s. Which of the two caused it isn't settled.
- **Record-only mode works on the camera.** Three runs were recorded on December 4 (36.7 min), but the drone shows in only a few seconds of them. Run 2 was cut on request with a new tool, `src/cut_recording.py`.

## Speed-ups

Each one was checked the same way: replay 20261201-144042 and 20261201-151823 every window (`--speed 0`) before and after, and compare every logged column of the CSV (box, event count, GRU score, alarm, vote, track, blade cell, frequency, score, box FFT): no logged result changed in any of the 1,105 windows. Each new kernel also has a self-test that compares it with the code it replaced.

| Change | Commit | The problem | The fix | Result (151823 unless noted) |
|---|---|---|---|---|
| GRU on the GPU | 10aebc2 | The GRU stayed on the CPU from the latency benchmark's setup, and was the slowest step | `Pipeline` takes `gru_device`; the live demo passes `cuda` (`--gru-device cpu` for comparisons). `bench_latency.gru_score` reads the device from the model. `Pipeline` itself still defaults to the CPU, so the evaluation scripts give the same numbers | GRU call: median 1.8 ms on the GPU against 10–11 ms on the CPU (thin models). Scores within 0.013 on a scale of about −11 to +15 |
| Blade FFT counting | e7e2323 | The FFT took 4–8 ms, but counting events took 130–500 ms on 4–10 M-event windows: a dozen numpy passes, then `box_score` read every event again | One compiled pass each (`_tile_counts`, `_box_counts` in `src/blade_detector.py`); the 2×2 tile sums only cover cells with at least 100 events | Blade time per window: mean 10.9 → 1.6 ms, worst 421 → 55 ms. All windows 23.8 → 7.0 ms mean |
| The box's events picked once | 419a636 | The CNN's box was read three times: its event count (43 ms), the GRU's mask, gathers and packets (130 ms), and the box FFT (22 ms), against 13 ms for the CNN and GRU themselves | `event_kernels.box_events` selects them in one compiled pass, with numpy's own arithmetic, and hands them to the count, the packets (`bench_latency.gru_score_packets`) and the box FFT (`BladeDetector.box_score_times`) | Windows with a box: 14.3 → 11.1 ms mean, 62 → 30 ms p95; worst window 239 → 117 ms |
| Event buffer | 75c45a0 | `recent()` joined the window's chunks with `np.concatenate`, a copy of every event before any work: 47 ms on a 9.85 M-event window, and outside the timed part, so it showed only as lag | `src/event_buffer.py`: one set of growing arrays that keeps and trims whole chunks as the deque did; `recent(since)` returns views | 48 ms → 0.01 ms for 10 M events. Wait outside the timed work: worst 45.6 → 7.9 ms; worst lag 162 → 103 ms |

The 10 m flight from start to finish (thin models, `--blade log`, GPU):

| | Before (Dec 3 morning) | After all four |
|---|---|---|
| All windows, mean | 23.8 ms | 5.4 ms |
| Windows with a box, p95 | 196 ms | about 30 ms |
| Worst window (9.85 M events) | 728 ms | 103 ms |

In that worst window what's left is box selection (39 ms), blade cells (41 ms), packets (10 ms), CNN and frames (8 ms), GRU (1 ms) and box FFT (4 ms). Box selection and blade counting both read every event, and could share one pass.

## The blade FFT: worth its time?

Cost now, against `--blade off`, both flights: 1.3–1.5 ms per window on average, 3.8–4.6 ms at p95, and 35 ms on the busiest window. Most of what remains is the whole-frame search (41 of 45 ms on the busiest window), which never feeds an alarm: only the box FFT does.

Benefit:

| | GRU alone | GRU or box FFT |
|---|---|---|
| FRED validation (converted, labelled): drone windows caught | 77.5% | 78.0% |
| FRED: confirmed by the 3-of-4 vote | 68.2% | 69.0% |
| FRED: single-window false alarms per minute | 9.5 | 10.1 |
| FRED: on top of E18 (sequential alarm) | 75.6% | 75.6% |
| Our 10 m flight (unlabelled): confirmed windows | 1 | 10 |
| Our 144042 (unlabelled): confirmed windows | 41 | 53 |

On our two flights the box FFT fired in 28 windows where the GRU didn't, and 24 of them peaked at 278–336 Hz, our drone's blade rate. So it looks useful on our camera, where the GRU rejects the far drone. `--blade alarm` stays off by default until its false-alarm rate is measured on our own drone-free footage.

## Live test, December 4 morning (20261204-082812)

The first run of the new code on the camera, with the thin models, `--blade log`, the GPU, display and recording. It fell behind:

| | |
|---|---|
| Windows | 300, plus 36 skipped |
| Per window | 135 ms mean, 231 ms p95 (replays: about 5 ms) |
| Lag | 1.07 s p95, 1.73 s worst |
| Events | 479.5 M in 84 s, 5.7 M/s on average, bursts of 8–9 M/s; no 120 Hz flicker, rhythms at 22–34 Hz (movement near the camera) |

Two things differed from the replays. The laptop was on battery in the Balanced power plan, with the GPU idling at 180 MHz when checked, and even quiet windows took about 100 ms. The scene was also 20–60× busier than the flights the code was tuned on, which keeps the camera's reader thread busy and competing with the main loop for Python's lock. The test that separates them, replaying this `.raw` at real speed (`--speed 1`) plugged in, hasn't been run.

## Recording, December 4

`--record-only` (added from Max's other laptop on this branch, d7289de) writes the `.raw` and the settings `.json`, shows an event view for aiming, and runs no models. It worked on the camera. Runs, clock times, run 2's cuts and the footage scan are in `docs/HANDOFF_2026-12-04.md`, "Recorded December 4". In short:

| Run | Stamp | Length | Events |
|---|---|---|---|
| 1 | 20261204-145148 | 5:39 | 64.3 M |
| 2 | 20261204-150109 | 15:58 | 70.8 M |
| 3 | 20261204-151756 | 15:02 | 31.1 M |

A scan for our drone's blade-pass peak found it in 11 s of run 1, 1 s of run 2 and 5 s of run 3, against 30–42 s per 2-minute flight on December 1. Two stretches look like the drone by eye: 14:53:54–57 (run 1) and 15:29:47–51 (run 3). Most of the busiest seconds are people close to the lens. A source on the left edge and one low in the frame hold about 200 Hz for minutes, probably LED lights flickering electronically; most box-FFT alarms in the replays of runs 2 and 3 are on them.

Runs 2 and 3 were replayed with the default models into `runs/live/20261204-150109.mp4` and `20261204-151756.mp4` (logs `20261204-182451.csv`, `-182452.csv`): no confirmed drone.

Run 2 was cut: 0–80, 195–205, 720–730, 820–860 and 900–920 s (160 s out, 797.6 s kept). `src/cut_recording.py` writes `<stamp>_cut.raw`, `_cut.json` and `_cut.mp4` beside the untouched originals, and the cut list to `experiments/recordings/<stamp>_cuts.json`. The cut `.raw` keeps every kept event's original timestamp, so the session's clock times still line up and the cuts are gaps. OpenEB's own cutter handles one stretch and restarts time at zero, so the events are re-encoded with OpenEB's EVT2 encoder instead, with one external-trigger event at the original start: OpenEB's readers shift time to the first timestamp in a file, and without it every time read back 80 s early. The cut `.raw` equals the original's kept events exactly and replays in the live demo.

## Files and commands

| File | What |
|---|---|
| `src/live_demo.py` | `--gru-device`; the box's events picked once; `EventBuffer` |
| `src/blade_detector.py` | compiled counting; `box_score_times`; the old numpy code kept as `_NumpyBlade` for checks |
| `src/event_kernels.py` | `box_events` |
| `src/bench_latency.py` | `gru_score` reads the device from the model; `gru_score_packets` |
| `src/event_buffer.py` | the event buffer |
| `src/cut_recording.py` | cut stretches out of a recording |
| `experiments/recordings/` | cut lists |

Self-tests, no data needed:

```
python -m src.blade_detector --check     # compiled counting = numpy, history, box scores
python -m src.event_kernels              # box_events = numpy, bit for bit; kernel timings
python -m src.event_buffer               # buffer = the old deque on 12,200 queries
python -m src.eval_silky --check
```

Running the camera and recordings (the venv is `C:\dev_area\venv\openeb-env`):

```
python -m src.live_demo --source live --finder cnn                              # live, models on the GPU
python -m src.live_demo --source live --record-only --iris 2 --focus inf        # record only (battery)
python -m src.live_demo --source runs/live/<stamp>.raw --finder cnn --blade log # replay with the models
python -m src.live_demo --source runs/live/<stamp>.raw --finder cnn --blade log --no-display --video runs/live/<stamp>.mp4
python -m src.cut_recording runs/live/<stamp> --cut 0-80 195-205               # cut stretches (seconds from the first event)
```

`--detector runs/silky-t1/thin-detector --gru runs/silky-t1/thin-gru` runs the fine-tuned models; the defaults are the Phase 3 weights.

## Open

- Live speed on the camera at high event rates: replay 20261204-082812 at `--speed 1`, plugged in and in the High Performance plan, to separate the battery from the reader thread.
- The box FFT's false-alarm rate on our camera, before `--blade alarm` becomes a default. Run 2 cut is a candidate for drone-free background if Max's notes confirm no drone in it.
- The whole-frame blade search costs most of the blade's time and never alarms; a box-only mode would remove it.
- The drone barely shows in the December 4 runs; the 20–30 m hovers are probably below what this camera resolves (5–8 px).
- The 15 µm pixel pitch is still unchecked against the datasheet.
