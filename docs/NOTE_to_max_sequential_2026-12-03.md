# Why your sequential test loses to the vote, and why E18 didn't (December 3, 2026)

From Chris. This compares your `src/sequential.py` (eb68436 on `max`) with E18 (`src/alarm_sequential.py`, `docs/RESULTS_overnight_2026-12-03.md`). It reads your code, `runs/sequential/live.json` and `live_val.json`. Nothing new was run or scored.

## It isn't the choice of h

In `live_val.json` the whole `sequential_curve` lies below the vote. At the vote's validation rate of 4.2 false alarms per minute the curve gives about 0.57 confirmed on drone against the vote's 0.68. So no h fixes it. Three things in the design add up to that, roughly in order of size.

**1. Evidence per window is weak, so it's slow to alarm.**
- The histogram tables compress the GRU. A score of 7 adds about +2.4, and a score of 2 (a clear fire for the vote) adds about +0.8.
- Reconstructing per-class bin probabilities from the `live.json` tables (quantile bins, 5,178 drone and 1,414 background boxes), the mean evidence per window is about:
  - **+1.8 on a drone box:** GRU +1.36, FFT +0.40;
  - **−1.7 on a background box:** GRU −1.39, FFT −0.35.
- The FFT term is weak: about 42% of drone boxes get negative FFT evidence.
- With h = 24.5 (matched to the vote's 8.8 per minute on training), a drone needs about **14 clean windows (about 3.5 s)** before it can alarm. `rates` counts every drone window, so each build-up window is a miss. The vote needs 3.

**2. The "no box" term resets tracks.** In `Sequential.update`, every track that didn't get this window's box takes `no_box` (−1.48). That term was fitted as "the window has no box at all", but it's applied as "this track didn't get the box". With 1 box per window, one window where the box lands on a distractor costs the drone's track about a window of evidence, and a few such windows take it back to 0. The vote's memory is "3 of the last 4 windows fired, any box", so it doesn't care where the box went in between.

**3. Low h alarms on stray windows.** Background boxes get positive evidence about 22% of the time per term. At h = 1 the curve gives 0.71 recall at 6.3 false alarms per minute. The evidence is too weak per window for any h to match the vote's 3-of-4 filtering.

**By size (inference, not measured):**
- **Under 10 px, the sequential test wins (0.87 against 0.72).** Small far drones sit in view for a long time, move little and score just under θ. The vote never fires on those, accumulation eventually does, and the build-up cost is spread over a long track.
- **64 px and up, it loses (0.16 against 0.36).** Large close drones already score badly with the GRU. They move fast in the image, so the box jumps and `no_box` resets the track before the build-up finishes.

## Why E18 came out the other way

- **Evidence:** the raw GRU logit, e = clip(s − θ, ±4). A confident window adds the full +4.
- **h:** 2.8–4.05, which is one strong window or two moderate ones. So E18 is in effect a soft vote with a short memory.
- **Tracks:** a track survives a gap of 2 windows with no penalty. A window that goes elsewhere doesn't touch the drone's track.
- **Data and metric:** original FRED, CNN with 1 box, voted recall over all validation recordings (`finder_fusion.summarise`). Yours is converted FRED, single-drone recordings, confirmed per drone window.

So the two results don't contradict each other. They're different alarms, and yours has the two weaknesses above.

## If we pick this up after December 8

1. Use the raw GRU logit (or an LLR table on the logit with less compression), and keep the FFT out until it carries more per-window information.
2. Apply `no_box` only when the window really has no box. A track that didn't get the box should just age out, as in E18 (gap of 2).
3. Run it on your training rows first. Validation has been scored about 30 times.

Caveat: the per-window means are reconstructed from the fitted tables, not measured on your box rows (`box_rows_live_*.json` aren't in the repo). The size explanation is a hypothesis. Neither changes the application: the 3-of-4 vote stays.
