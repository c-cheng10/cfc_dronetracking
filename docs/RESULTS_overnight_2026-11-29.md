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
