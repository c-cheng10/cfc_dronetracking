# Live demo on our SilkyEvCam, November 30, 2026

Max, with Claude Code. Chris: this answers section 1 of `docs/HANDOFF_to_max_2026-11-30.md`.

`src/live_demo.py` runs on our camera. With a still scene it keeps up easily (about 20 ms per window against the 250 ms budget). When something moves near the lens the event rate jumps a thousandfold and the loop falls behind, by up to 8.4 s. It has not confirmed a drone yet: in four sessions the GRU fired on single windows but never 3 of 4.

## Setup

- Camera: SilkyEvCam Gen3.1, USB `VID_31F7&PID_0002`, firmware v03.09.00C, serial 00001102, 640×480. I haven't checked the 15 µm pixel pitch against the datasheet yet, so the bearings still assume it.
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

Per second, from `20261130-210827.raw`: 3–7 thousand events/s with a still scene, and 3–16 million/s while something moved near the camera. Raw files grew at 5–20 MB/s during motion (855 MB for 142 s in 212357). The annotated MP4 compresses badly because of the noise: 740 MB for 142.6 s, about 5 MB/s.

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

Next, in order: read the camera on its own thread and skip windows that are already stale (resetting the vote), so lag stays bounded at any event rate; then cut the costs above (bigger chunks, a rolling buffer instead of re-joining, cheaper frame building and drawing).

### Timestamps

The HAL logs `Evt3 protocol violation detected: NonMonotonicTimeHigh` at startup. In 368.7 million events from 210827, 124 timestamps stepped backwards by up to 4,095 µs. The fix sorts each chunk and lifts the rare event that falls before the previous chunk's end onto that end. 212357 had 1 NaN window; its replay after the fix had 0.

### Hot pixels

Calibration masked 115 and 129 pixels in a still room, but 66,542 and 174,741 when the scene moved during the first 10 s. Only Phase 1's grid uses the mask, so the CNN runs weren't affected, but anyone using `--finder phase1` needs an empty, still scene at startup.

### Quiet room

In the still room the CNN proposed the same 19×15 px box at about (33, 274) in nearly every window, about 66 events per window, probably a flickering or hot pixel cluster. The GRU rejected it every time (best p = 0.37, against a threshold of p = 0.47).

### Camera features

The Gen3.1 has no hardware event rate controller or anti-flicker module (the HAL returns `None` for both), so rate limiting has to happen in software. ROI and biases are available. Defaults: `bias_diff` 299, `bias_diff_off` 221, `bias_diff_on` 384, `bias_fo` 1477, `bias_hpf` 1448, `bias_pr` 1250, `bias_refr` 1500.

## Not done yet

- A flight test: the Mini 4K outdoors at 5–10 m against sky, with the view empty for the first 10 s.
- `--cnn-upscale` and `--cell-px` are still unchosen. They need those flight recordings.
- The speed fixes above.
- Noise: the background noise is heavy indoors. Candidates are an event filter that drops isolated events, bias tuning, more light, and masking hot pixels in the display. A Kalman filter on the track would smooth the box but won't remove noise events.
- The pixel pitch check against the datasheet.

The `.raw` and `.mp4` files are too big for git (GitHub refuses files over 100 MB) and stay on Max's laptop in `runs/live/`.
