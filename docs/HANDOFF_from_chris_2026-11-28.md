# Handoff from Chris, 2026-11-28: the live demo, then review

**This file is written for Max's Claude.** Max's computer has the SilkyEvCam set up. Your job is to build the live demo, run it with Max, produce the evidence the IDEaS application needs, and report back. The application is due **Tuesday, December 1, 2026 at 2:00 PM EDT**, so everything for Chris must be ready by **Monday, November 30 at 6 PM**.

Do the tasks in order. Task 1 to 3 are the deadline; Task 4 and 5 can wait until after December 1.

## Ground rules

- Don't commit or push unless Max tells you to. Nothing you push carries a Claude co-author line.
- Never edit `experiments/phase3_sequences.json`. The test (challenging) split stays closed. Don't change shared training code.
- The demo uses **frozen** parts, exactly the pipeline whose numbers are in the application. Don't tune anything on FRED's validation recordings.
- No names, phone numbers or emails in the repo.
- Honesty, on screen and in the logs: a replayed source is labelled REPLAY, and a track coasting on events without a GRU alarm looks different from a confirmed one. The application is signed as a true description of the system.
- Ask Max before installing anything.

## Task 1: build `src/live_demo.py`

One new file. Reuse the repo's functions; don't change them.

```
python -m src.live_demo --source live --focal-mm 16        # the camera
python -m src.live_demo --source path/to/recording.raw     # replay a camera recording
python -m src.live_demo --source train/NN                  # replay a FRED recording at real-time speed
```

### Input
- **Live and .raw:** the Metavision SDK (or OpenEB) on Max's machine. `metavision_core.event_io.EventsIterator(input_path="")` opens the first camera, or pass a `.raw` path. Events carry `x, y, p, t` (t in µs). Check this against the SDK samples installed there (`metavision_simple_recorder` shows how to record at the same time).
- **FRED replay:** `src.finder_cnn.load_events(name)`, fed in real time by wall clock. For dry runs use a recording from `load_splits("phase3")[0]` (training), never one from validation or test.
- **Always record raw events** in live mode, to `runs/live/<timestamp>.raw`. `runs/` is gitignored.

### Every 0.25 s, on the last 0.5 s of events (the scored pipeline)
1. **Hot pixels:** at startup, record 10 s of the empty scene and compute `phase1_find.hot_pixel_mask(x, y, t, 0.9)` once. Drop those pixels from then on.
2. **Finder:** the frozen Phase 1 parameters in `experiments/phase1_find_params.json` (`cell_px` 48, `k_mean` 16, `min_count` 10, `max_cands` 1). Build the cell-count grid of the window and call `phase1_find.find_candidates(grid, prm)`, using `k_mean` as in that file.
3. **Packets:** for each box, copy the body of `proposals()` in `src/finder_gru.py`: events inside the box, `t` in ms from the window start, then `packets_from_events`, and the count as `log1p(n inside)`.
4. **GRU:** `time_gru`, **seed 0** (fixed now, so no cherry-picking): weights `runs/phase3-2026-11-24/lr0.01/time_gru/seed_0.pt`, threshold `runs[0]["threshold"]` in that folder's `results.json`. Build it with `PACKET_ARMS["time_gru"]`, then `tensors(...)` and `predict(...)` from `src/train/packets.py`, exactly as `finder_gru.main()` does. The count statistics are the mean and std of the training counts from `load_packets(load_splits("phase3")[0])`. Compute them once and save them to `runs/live_demo_count_stats.json`, so startup is quick.
5. **Vote:** 3 alarms in the last 4 windows, as in `vote()` in `src/finder_gru.py`.

If `runs/phase3-2026-11-24/` isn't on Max's machine, stop and ask Chris for the weights. Don't retrain.

### Tracker (display only; it never creates an alarm)
- Each voted alarm updates the nearest track whose box centre is within 50 px, or starts a new track with a new ID.
- Between 0.25 s updates, at about 30 Hz, move each track to the centre of the events within its box, grown by 25 px, in the last 33 ms. Keep the box size.
- When the GRU misses a window, the track **coasts** on events. It is dropped after 1 s without a voted alarm, or as soon as its box has fewer than 5 events in 33 ms.
- Keep a trail of the last 2 s of centres.

### Display (OpenCV, if installed)
- The last 33 ms of events, with on and off polarity in two colours.
- Confirmed tracks: solid box. Coasting tracks: dashed box, with the word COASTING.
- Label: track ID, GRU score, azimuth and elevation.
  - `az = degrees(atan((cx - W/2) * pitch_mm / focal_mm))`, and elevation likewise with `H/2 - cy`.
  - `pitch_mm = 0.015` is assumed. Check it against the SilkyEvCam datasheet and fix it if it's wrong.
- The trail as a line.
- A banner reading `LIVE` or `REPLAY: <source>`, plus the time and the processing time per window.
- A beep when a new track is confirmed (`winsound.Beep` on Windows).

### Logs
- `runs/live/<timestamp>.csv`, one row per window: wall time, window start, box, event count, GRU score, alarm, voted, track ID, coasting.
- At exit, print the mean and 95th-percentile processing time per window. Real time means the 95th percentile is under 250 ms.

### Known risk: resolution
FRED is 1280×720, and every finder parameter was set there. The SilkyEvCam is 640×480 (check this), with a different event rate.
- The GRU uses only timing and polarity (`FEATURES["time"]`), so it should transfer. The finder's thresholds and cell size might not.
- **Run it frozen first.** If the finder never boxes a drone flying 10–20 m away, you may re-tune `min_count` and `cell_px` on a flight recorded on Max's own camera (never on FRED validation).
- Save the new values to `runs/live_demo_params.json` and tell Chris. The application then has to say that the live configuration differs from the scored one.

## Task 2: test it, then shoot

Acceptance checks, in order. Write each result down.
1. **FRED replay** of a training recording: the box follows the drone, and the 95th percentile is under 250 ms.
2. **Live, empty scene, 5 minutes:** count the voted false alarms.
3. **Live, a drone at 10–20 m:** it is confirmed and tracked.
4. **Setup time:** from the case closed to the first live frame, timed with a stopwatch. This answers form item 3.1.4.
5. **Range:** fly straight away from the camera across the view and note the distance (phone GPS or paced) where the track is lost. Do it twice.

**The video:** 3 minutes at most, unedited, 1080p, MP4 or MOV. Real footage, with FRED playback not as the main content. Use one continuous take:
1. 0:00–0:20: wide shot of the operator, tripod, camera and laptop, outdoors. Say the date and place.
2. 0:20–0:40: the operator starts the software, and the live view appears.
3. 0:40–1:40: the drone flies in at 20–50 m. Film the laptop screen, with the drone in frame if possible. The box appears with its bearing, and the beep sounds. Fly out of view and back once.
4. 1:40–2:10: the drone hovers, and the alarm holds.
5. 2:10–2:30: the drone lands, and the alarm clears. Show 15 s of empty scene with no alarm.

**The camera stays on a tripod and never moves.** Panning makes the whole scene fire. Fly across the view, not straight at the camera.

**The photo:** 16:9 JPEG under 15 MB, unedited. The camera and lens on the tripod, the laptop showing the live view, and a person or tape measure in frame for scale.

Flying a drone under 250 g away from people needs no Transport Canada certificate. Stay under 122 m, keep it in sight, and stay away from airports.

## Task 3: report to Chris

- Write `docs/LIVE_DEMO_RESULTS_2026-11-29.md` with:
  - the five check results;
  - the processing times;
  - the lens focal length and the confirmed pixel pitch;
  - whether the finder parameters stayed frozen;
  - anything that didn't work.
- Send the video, the photo, one raw recording and its CSV to Chris directly. They are too big for the repo.
- **If there is no working live run by Monday at noon, tell Chris right away.** Don't wait for the evening.

## Task 4: after December 1, review Chris's changes on this branch

You own these files, so nothing merges before you've read the diff (`git diff chris...cnn-finder`; the branch is off `chris`).

| File | Change |
|---|---|
| `src/data/fred_detection.py` | The frame code moved into `event_frame()`. The cached images are byte-identical. |
| `src/train/event_detector.py` | New option `--split phase1\|phase3` (default phase1); the split is saved in `results.json`. |
| `src/finder2.py` | `run_sequence` takes an optional `propose_fn`. The default behaviour is unchanged. |
| `src/finder_gru.py` | New options `--finder phase1\|cnn`, `--detector`, `--max-cands`. The Phase 1 path reproduces the earlier numbers exactly. |
| `src/finder_cnn.py` | New: boxes from the CNN detector, run on 3 frames per window and merged. |
| `docs/PLAN_cell_gru_finder.md` | New plan, shelved. |

**Results.** The detector was trained on the Phase 3 training recordings: 8 epochs, 5 seeds, AP50 0.757 ± 0.008. Everything else is on the Phase 3 validation recordings, paired by seed:

| | Finder recall | GRU recall | False/min | Voted recall | Voted false/min |
|---|---|---|---|---|---|
| Phase 1 finder, 1 box | 0.662 | 0.606 | 12.9 | 0.535 | 6.44 |
| CNN finder, 1 box | **0.800** | 0.626 | 13.1 | 0.533 | 5.99 |
| CNN finder, 3 boxes | 0.881 | 0.714 | 48.9 | 0.648 | 35.4 |

- The CNN finds many more drones, but the GRU rejects most of the extra ones: it confirms 78% of the CNN's hits, against 92% of Phase 1's.
- `time_gru_aug` with the CNN at 1 box has 5.4 fewer false alarms per minute, in 5 of 5 seeds, at the same recall.
- The bottleneck is now the GRU, not the finder.

## Task 5: after December 1, proposed fixes (they need Max's agreement)

1. **Track-based voting:** require the same track across the 3 of 4 windows, not just any box. Reuse the Task 1 tracker. This changes `vote()`.
2. **Retrain the GRU on CNN boxes** from the training recordings, with the detector trained in 2 folds so each half gets boxes from a model that never saw it. It is a new arm, about 4 hours of CPU for the detectors.
3. **Combine the detector's probability with the GRU score**, fitted on training recordings only.
4. **Re-pick the GRU thresholds on CNN boxes** from the training recordings.

If Max agrees, this machine can run item 2 overnight after the shoot. Not before; the demo needs the CPU.
