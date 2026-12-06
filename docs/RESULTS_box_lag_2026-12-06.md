# The drawn box trailing a fast drone (December 6, 2026)

Max with Claude Code. Display only: which windows alarm, and their scores, are unchanged.

## The problem

On December 6's live run (`runs/live/20261206-143551`, `ours-gru` with the thinned CNN), the drone was flown in sport mode, up to 12 m/s. When it passed in front of the camera, the box often showed where it had been rather than where it was. One pixel covers 1.9 mm per metre of distance, so 12 m/s across the view is about 6,300 ÷ distance (m) px/s: 1,260 px/s at 5 m, 630 px/s at 10 m. December 5's labelled flight never went above 400 px/s.

## Two causes

1. **The alarm box can be a third of a second old.** Each 0.25 s, the CNN looks at three 33 ms frames ending 333, 167 and 0 ms before the window does. The box given to the tracker was the best of the three, often an older frame. The alarm then reaches the tracker about 36 ms later (82 ms at p95). At 10 m and 12 m/s, 333 ms plus processing is about 235 px of travel.
2. **The `handoff` tracker took every alarm's box as the drone's position**, pulling a track that was following the drone back to that older position. It also searches only 25 px around its prediction each 33 ms, about 750 px/s at most, and drops a track when it loses it. The next alarm then starts a new track at the old box. In the replay of December 6, 109 of 165 alarms started a new track; the live run counted 108.

## The change

- `live_demo.Pipeline.window` also sets `display`: the best box of the newest frame that has one (≥ `MIN_PROB`), and that frame's end time. The live demo gives the tracker this box instead of the scored one. The GRU still scores the best box over all three frames, as validated.
- `Tracker.alarm(..., box_t_us)`: given the time the box shows, a track is linked and checked against where it was then (from its trail), not where it is now. A track that was on the box (within its half-size plus 25 px) keeps its own newer centre and velocity, and the alarm only refreshes it. Without `box_t_us`, the tracker behaves as before, so `src/demo_replay.py` and the E15 numbers are unchanged.
- `--tracker auto` is now `fast` with the CNN too. E15b picked `handoff` for the CNN on FRED (`fast` against it: IoU +0.021, on-drone −0.010, off-drone 5.9 against 3.3 s/min). On our camera, `fast` keeps up with a fast drone and restarts far fewer tracks (below).

`src/tracker.py`'s self-check now includes a late alarm: a box that shows the drone 150 ms ago used to pull the track back by 40 px at 300 px/s (`handoff`) and 200 px at 1,500 px/s (`fast`). With the box's time, the track stays within 0.1–3.8 px.

## Results (`src/eval_box_lag.py`, alarms reaching the tracker 40 ms after their window)

The live demo's Pipeline, vote and Tracker are replayed over every window in order: `ours-gru` with `thin-detector`, the GRU at its FRED threshold (1.179). "before" is `handoff` given the scored box, which the live demo used until now.

**December 5, labelled** (`runs/box-lag/dec5.json`, 321 voted alarms, label speeds all under 400 px/s):

| Display | Tracks started | Pull-back at an alarm, median / p90 | On-drone, 50–150 / 150–400 px/s | Centre error, 50–150 / 150–400 px/s | Lag, 150–400 px/s | Off-drone |
|---|---|---|---|---|---|---|
| before | 235 | 17.3 / 35.2 px | 0.419 / 0.635 | 4.1 / 3.8 px | 5 ms | 0.0 s/min |
| `handoff`, newest box and time | 229 | 0 / 0 px | 0.419 / 0.682 | 3.0 / 2.8 px | 4 ms | 0.0 s/min |
| **`fast`, newest box and time** | **42** | 0 / 0 px | **0.515 / 0.682** | **2.7 / 2.3 px** | **0 ms** | 0.7 s/min |

**December 6, sport mode, unlabelled** (`runs/box-lag/dec6.json`, 165 voted alarms; continuity only):

| Display | Tracks started | Alarms that refreshed a moving track | Pull-back, median / p90 |
|---|---|---|---|
| before | 109 | 54 | 24.1 / 43.0 px |
| `handoff`, newest box and time | 90 | 72 | 0 / 0 px |
| **`fast`, newest box and time** | **48** | **101** | 0 / 0 px (max 70.5: one re-acquisition) |

A 260 s headless replay of December 6 through the live loop itself confirmed 46 tracks with the new default, against 82 with `handoff` and the newest box.

## Limits

- **Nothing labelled is faster than 400 px/s**, so the fast case is shown by continuity (tracks restarted, boxes pulled back), not against the drone's true position. Labelling a sport-mode pass would score it.
- **Off-drone is optimistic here.** `ours-gru` was fine-tuned on December 5's first flight and on the background from run 2 and run 4 before takeoff, so it rarely alarms on that background. On FRED, `fast` with the CNN showed 5.9 s/min off-drone against 3.3 (E15b).
- **IoU drops.** One frame's box is smaller than the best-of-three, so IoU against the labels falls (150–400 px/s: 0.236 before, 0.201 `fast`). Where the box is matters more than its size here.
- **A hovering drone (under 50 px/s):** `fast` shows a box far more often (on-drone 0.296 against 0.067), because it holds a box for up to 1 s when events thin out. Its centre error there is 12.7 px against 7.4.

## Reproduce

```
python -m src.eval_box_lag --raw runs/live/20261205-161704.raw --labels experiments/labels/20261205-161704_coordinates.txt --until 782.9 --out runs/box-lag/dec5.json
python -m src.eval_box_lag --raw runs/live/20261206-143551.raw --out runs/box-lag/dec6.json
```

Use the OpenEB venv (`C:\dev_area\venv\openeb-env`). The `.raw` files are outside git.
