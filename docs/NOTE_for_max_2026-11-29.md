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

## Not for the demo or the application (review after December 1)

The GRU trained on CNN boxes and the spatial vote are in the same branch. They're unconfirmed, and your call. See the results doc, "For Max".
