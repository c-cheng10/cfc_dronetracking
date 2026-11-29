# Overnight results, November 29, 2026 (Chris's machine)

Settings were fixed in `docs/PLAN_overnight_2026-11-29.md` (commit ada4df6) before anything was scored. Everything is scored on Phase 3 validation; the test split stays closed. The application's numbers are unchanged.

Hardware: RTX 4060 Laptop GPU and 22 logical cores. The laptop ran on battery (Balanced power plan) until about 2:40 AM, which slows timings but not results.

## E1. 2-fold detector

Validation AP50, 5 seeds:

| Detector | Trained on | AP50 |
|---|---|---|
| fold_0 | the 11 fold-1 recordings | 0.765 ± 0.013 |
| fold_1 | the 11 fold-0 recordings | **0.629 ± 0.039** |
| full (`runs/fred-detector-phase3`) | all 22 | 0.757 ± 0.008 |

The folds aren't equal. A detector trained only on the fold-0 recordings is much weaker, which says those recordings teach less. Fold 1 holds the two `test/` recordings and three Tello recordings.

So the out-of-fold boxes on the fold-1 recordings come from a weaker detector than the validation boxes do. Thresholds and fusion weights fitted on out-of-fold boxes (E3, E4) are therefore fitted on somewhat worse boxes than they meet on validation. The rule was fixed in advance, so it stays, and this is a caveat on E3 to E6.

Files: `runs/fred-detector-phase3-folds/`.

## E8. Tracker on events alone (`src/tracker.py`)

Each validation recording's longest track. The tracker gets one ground-truth start and no further alarms, so this is the worst case. Live, a voted alarm re-anchors the track every 0.25 s.

| Drone | Recordings | Followed (share of track), handoff / hold | Typical centre error |
|---|---|---|---|
| DJI Mini 2 | 3 | 1.00 / 1.00 | 5 px |
| DJI Mini 3 | 2 | 0.69 and 0.40 / 0.70 and 1.00 | 3 px |
| DJI Tello EDU | 3 | 1.00 / 1.00 | 4–9 px, but train/164 locked onto something else from the start (737 px) |
| Betafpv air75 | 3 | 0.01–0.06 / 0.03–1.00 | 2–3 px while held; train/13 locked onto clutter (347–431 px) |
| DarwinFPV cineape20 | 4 | 0.01–1.00 / 0.02–1.00 | 7–9 px while held; with hold, train/75 drifted (529 px) |

Overall:
- **handoff** follows 0.55 of the track length (median 0.69), with a median error of 4.9 px and the centre inside the box 77% of the time.
- **hold** follows 0.69 (median 1.00), with a median error of 4.9 px and the centre inside the box 68% of the time.

What it means:
- **On the DJI drones, the class closest to the DJI Mini 4K we demo with, the tracker follows the whole flight within a few pixels.** The handoff rule loses the Mini 3 in test/93 partway through; the hold rule keeps it.
- **Small FPV drones (Betafpv, DarwinFPV) give fewer than 5 events per 33 ms, so the handoff rule drops them within seconds.** The hold rule keeps them longer but sometimes drifts onto something else (train/95, train/75).
- **The tracker can't tell a drone from clutter.** Twice it locked onto the wrong object at the start. Live, the GRU alarms and the 1 s timeout are what stop a wrong box from staying on screen.
- For the demo: use **handoff** (a dropped track is honest; a drifting box on stage isn't). The DJI Mini 4K should behave like the Mini 2.

Per-step cost is 0.3 ms mean and 1.8 ms max, against a 33 ms budget.

Files: `runs/tracker-check.json`.

## E11. Demo replay: finder → GRU → vote → tracker

All 15 validation recordings (27.6 camera-minutes), Phase 1 finder at 1 box, `time_gru` at its own threshold, 3-of-4 vote, 5 seeds:

| Display | Drone boxed (share of time) | Box on nothing (s per minute) |
|---|---|---|
| Voted alarm boxes alone | 0.269 ± 0.007 | 14.6 ± 1.3 |
| **With the tracker** | **0.598 ± 0.017** | **8.3 ± 1.5** |

Paired difference in time boxed: **+0.329 ± 0.010**, higher in all 5 seeds.

What it means:
- **The tracker more than doubles the time the drone is boxed** while it flies (27% → 60%), and cuts the time a box sits on nothing by 43%.
- The reason: an alarm box comes every 0.25 s and covers a 0.5 s swept area, while the tracker re-centres on the drone 30 times a second.
- This is the "tracks the drone while it's flying" requirement for the demo, measured.
- About 60% boxed overall includes the small FPV drones (see E8). The DJI-class numbers will be higher, but they weren't broken out because that wasn't in the plan.

Ground truth is matched at each 30 Hz step to the annotation nearest it (within half a step). The plan said "at every annotation time", which is the same thing to within 17 ms.

Files: `runs/demo-replay.json`.

## E7. Which drones does the GRU reject? (diagnostic)

The share of validation drone hits that the baseline GRU accepts, mean ± std over 5 seeds, at 1 box per window:

| Drone | CNN boxes | Phase 1 boxes |
|---|---|---|
| DJI Mini 2 | 0.970 ± 0.014 | 0.958 ± 0.026 |
| DJI Mini 3 | 0.921 ± 0.035 | 0.977 ± 0.012 |
| DJI Tello EDU | 0.868 ± 0.042 | 0.955 ± 0.022 |
| **Betafpv air75** | **0.489 ± 0.064** | 0.872 ± 0.034 |
| **DarwinFPV cineape20** | **0.601 ± 0.056** | 0.845 ± 0.037 |
| Drone in fewer than 12 of ~15 frames | 0.327 ± 0.101 | 0.515 ± 0.140 |
| All | 0.773 | 0.904 |

By box size (area in px², quartiles over all CNN hits):

| CNN box area | 437–1,821 | 1,821–2,732 | 2,732–4,230 | over 4,230 |
|---|---|---|---|---|
| Accepted | 0.554 | 0.786 | 0.838 | 0.913 |

By event count in the box: 0.554 / 0.685 / 0.896 / 0.956 from the fewest-events quartile to the most. Phase 1's fewest-events quartile is accepted at 0.820.

By CNN confidence: 0.674 / 0.763 / 0.810 / 0.851 from the least to the most confident quartile.

What it means:
- **The GRU's losses on CNN boxes are almost all small FPV drones in small boxes.** It accepts 87–97% of the DJI drones the CNN finds, which is about what it does on Phase 1 boxes.
- The drones themselves aren't the problem. The same Betafpv and DarwinFPV drones are accepted at 85–87% inside Phase 1's boxes. Phase 1 boxes are never smaller than one 48 px grid cell. The CNN boxes these drones fit tightly, often 20–40 px across, so they hold too few events for the GRU.
- **So the fix is about box size or retraining, not about the drones.** One untested option is to grow small CNN boxes to at least 48 px before building packets. It isn't in tonight's plan, so it's for Max to agree to first.
- The CNN's confidence carries information the GRU lacks (acceptance rises with it), which is the case for fusion (E4).
- For the demo with the DJI Mini 4K, the GRU-on-CNN gap barely matters: DJI-class drones are accepted at 87–97% either way.

Files: `runs/finder-misses.json`.
