# Note for Max, November 29, 2026: the tracker is written, so use it

This is an addendum to `docs/HANDOFF_from_chris_2026-11-28.md`. Everything there still holds, except that you don't need to write the tracker.

## Use `src/tracker.py` for Task 1's tracker

It implements the handoff spec: link within 50 px, 30 Hz re-centring on events in the box grown by 25 px, coasting, dropping after 1 s without a voted alarm, a 2 s trail, and bearing.

```python
from src.tracker import Tracker, bearing
tracker = Tracker()                          # rule "handoff": drop a box with fewer than 5 events in 33 ms
# every 0.25 s, for each voted alarm:
tracker.alarm(window_end_us, box_xyxy, gru_score)
# every ~33 ms, with that slice's events (hot pixels already masked):
for track in tracker.step(now_us, x, y):
    track.box, track.trail, track.coasting, track.id, track.score
    az, el = bearing(*track.centre, width, height, focal_mm)   # pitch_mm defaults to 0.015; check the SilkyEvCam's pixel pitch
```

`src/demo_replay.py` shows the whole loop (finder → GRU → 3-of-4 vote → tracker) running on FRED recordings. Copy its `replay()` structure for the live loop.

## What it does on validation (`docs/RESULTS_overnight_2026-11-29.md`)

- In the replayed demo loop, the drone is boxed 60% of the time while it flies, against 27% from alarm boxes alone (5 seeds, +0.33, all 5 higher).
- On DJI drones it follows the whole flight within about 5 px once started. Small FPV drones get dropped within seconds (too few events).
- By drone type, the DJI Mini 2 (closest to our Mini 4K) is boxed 51% of the time and the Mini 3 91%. The Mini 2's limit is how often the finder and GRU confirm it, not the tracker. Expect roughly half the flight boxed in the demo, and closer is better.
- A tracker step takes 0.1 ms. The Phase 1 finder + GRU take 15 ms per window (95th percentile) on Chris's laptop on AC power. **On battery the same code was 3–4× slower, so run the demo plugged in and measure on your machine.**

## Your call: try the CNN finder in the demo

In the replayed demo loop with the **original** GRU, swapping the Phase 1 finder for the CNN finder at 1 box (`src/finder_cnn.py`, `runs/fred-detector-phase3/seed_0.pt`, top proposal per window) changes how often the drone is boxed:

| Drone | CNN | Phase 1 |
|---|---|---|
| DJI Mini 2, closest to the Mini 4K | **93%** | 51% |
| Tello | 86% | 64% |
| All drones | 64% | 60% |

The CNN also leaves 60% less time with a box on nothing, and it's 33 ms per window on CPU. 5 seeds, Mini 2 higher in all 5. It's worse on small FPV drones, which we don't fly.

Suggested order on the live camera:
1. Get Phase 1 working end to end first, as the fallback.
2. Then try the CNN on the same recording, and keep it if it boxes the Mini 4K more.
3. Watch for resolution: the CNN learned FRED's 1280×720 (input downscaled 2× to 640×360).
4. Tell Chris which finder the video uses, because the application has to describe that pipeline. CNN 1-box validation is 53% voted recall at 6.0 false alarms per minute; Phase 1 is 54% at 6.4.

## Camera resolution trap (both finders)

The code assumes FRED's 1280×720: `phase1_find.WIDTH, HEIGHT`, and `fred_detection.event_frame`, which halves coordinates and **silently drops events outside 640×360**. If the SilkyEvCam is 640×480:
- **CNN:** the detector is fully convolutional and takes any frame size divisible by 4. Build frames at scale 1 with height 480 (a 2×480×640 bincount, the same as `event_frame` but without the halving and with the real height). With a similar field of view, one VGA pixel covers about what one input pixel covered in training. Don't use `event_frame` as it is: at scale 2 drones come out half their trained size, and at scale 1 the bottom 120 rows are thrown away. Boxes come back in input pixels, so skip the `* SCALE`.
- **Phase 1:** `cell_px` 48 was tuned at 1280 wide. At 640 wide the same field of view is about 24 px per cell. Re-tune it only on your own recording, as the handoff says.
- **Lens:** the field of view sets how big the drone looks. The closer it is to FRED's, the better both finders transfer.

Per-window code for both finders, exactly as the live loop would run it, is in `src/bench_latency.py` (`main()`, the timed blocks).

## Not for the demo or the application (review after December 1)

The GRU trained on CNN boxes and the spatial vote are in the same branch. They're unconfirmed, and your call. See the results doc, "For Max".

## Application drafts, for your review

`docs/application/`: the DND 6069 answers, the test plan and the one-pager, as of November 29. Copies of Chris's drafts: send changes to Chris rather than editing them here. `[FILL]` marks facts still missing, and `[ONLY IF DONE]` marks claims that need the live demo first. Every number should trace to `docs/FINDINGS.md`.
