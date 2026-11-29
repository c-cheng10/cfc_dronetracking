# Overnight results, November 29, 2026 (Chris's machine)

Settings were fixed in `docs/PLAN_overnight_2026-11-29.md` (commit ada4df6) before anything was scored. Everything is scored on Phase 3 validation; the test split stays closed. The application's numbers are unchanged.

Hardware: RTX 4060 Laptop GPU and 22 logical cores. The laptop ran on battery (Balanced power plan) until about 2:40 AM, which slows timings but not results.

## Summary

1. **Retraining the GRU on CNN boxes fixes the GRU bottleneck.** AUC on CNN boxes rises by +0.04 at 1 box and +0.08 at 3 boxes, in all 5 seeds. With CNN 3 boxes it reaches 0.934–0.936, level with the application's Phase 1 pipeline (0.931).
2. **The best new pipeline is CNN 3 boxes + fine-tuned GRU + the spatial vote.** It matches the application's voted recall (0.522 against 0.535, paired −0.013 ± 0.032) at **half the false alarms**: 3.3 against 6.4 per minute, lower in all 5 seeds. It was picked as the best of about 14 scored setups, so it needs confirming on fresh data before it's claimed.
3. **For the demo, the tracker more than doubles the time the drone is boxed** (27% → 60%, E11), and the pipeline runs at 15 ms per window (95th percentile) against a 250 ms budget (E9).
4. **For the demo's drone class, the CNN finder is much better than Phase 1** (E14). A DJI Mini 2 is boxed 93% of the time instead of 51% (+0.42, 5/5 seeds), with the existing GRU and detector and nothing retrained. With Phase 1, expect only about half the Mini 2's flight boxed (E12).
5. **The GRU's rejections on CNN boxes are small FPV drones** (E7). DJI-class drones are accepted at 87–97%. The cause isn't too few events: growing the boxes doesn't help (E13). It's never having trained on CNN boxes, which E6 fixes.
6. **The CfC still trails the GRU on real Phase 1 boxes** (AUC 0.910 against 0.931, E10). On CNN boxes the two are level.

**What could change before December 1, and what can't:**
- The new models (E6) and the spatial vote stay out of the application and the demo. They change models Max owns, need his agreement, and were picked from many setups on validation.
- **The one change worth making before December 1 is the demo's finder (E14),** and it's Max's call, on his live camera. It uses only existing models and settings fixed on November 28. If the video shows the CNN pipeline, the application must quote the CNN 1-box numbers (53% voted recall, 6.0 false alarms per minute) instead of Phase 1's (54%, 6.4). Both are measured; don't mix them.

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
- ~~About 60% boxed overall includes the small FPV drones (see E8). The DJI-class numbers will be higher.~~ **Corrected by E12 below:** this holds for the Mini 3 and Tello, but **not for the DJI Mini 2, the class closest to the demo's Mini 4K, which is boxed 51% of the time.**

### E12. The same replay by drone type

Each recording is grouped by its annotated drone class. Mean ± std over 5 seeds:

| Drone (recordings) | Boxed, tracker | Boxed, alarms only | Box on nothing, tracker / alarms (s per min) |
|---|---|---|---|
| DJI Mini 2 (3) | 0.513 ± 0.023 | 0.333 ± 0.015 | 3.4 / 4.6 |
| DJI Mini 3 (2) | **0.909 ± 0.004** | 0.551 ± 0.009 | 1.9 / 16.6 |
| DJI Tello EDU (3) | 0.636 ± 0.012 | 0.533 ± 0.017 | 1.4 / 3.5 |
| Betafpv air75 (3) | 0.486 ± 0.019 | 0.042 ± 0.003 | 14.2 / 20.3 |
| DarwinFPV cineape20 (3) | 0.502 ± 0.026 | 0.050 ± 0.002 | 14.4 / 24.6 |
| Two types (1) | 0.667 ± 0.029 | 0.155 ± 0.007 | 17.4 / 22.9 |

What it means:
- **On the DJI drones, boxes rarely sit on nothing** (1.4–3.4 s per minute with the tracker). Nearly all the off-drone box time comes from the FPV recordings.
- **The Mini 2's 51% isn't a tracker failure.** In E8, started once, the tracker followed all three Mini 2 flights end to end. The limit is upstream: the Phase 1 finder and GRU confirm the Mini 2 less often, so there are fewer alarms to start and re-anchor tracks. **Expect roughly half the flight boxed for the Mini 4K in the demo, not 90%.** Max's live test will give the real number, and the drone's distance matters most.
- For the FPV drones, the alarm boxes almost never count as covering the drone (4–5%) while the tracker does (49–50%). Phase 1's box is a 0.5 s swept cluster, and a small fast drone is rarely at its centre. The tracker re-centres on the drone's events.

Files: `runs/demo-replay.json` (per recording and seed; E11's totals are identical to `runs/demo-replay-e11.json`).

Ground truth is matched at each 30 Hz step to the annotation nearest it (within half a step). The plan said "at every annotation time", which is the same thing to within 17 ms.

Files: `runs/demo-replay.json`.

### E14. The same replay with CNN boxes and the original GRU

Cached CNN validation boxes at 1 box per window, scored by the original `time_gru` at its own threshold, with nothing retrained or re-tuned. Tracker display, paired by seed against the Phase 1 replay (E12):

| Drone | Boxed, CNN | Boxed, Phase 1 | Paired difference | Box on nothing, CNN / Phase 1 (s per min) |
|---|---|---|---|---|
| **DJI Mini 2** | **0.933 ± 0.015** | 0.513 | **+0.421 ± 0.018 (5/5 higher)** | 5.4 / 3.4 |
| DJI Tello EDU | 0.861 ± 0.050 | 0.636 | +0.225 ± 0.050 (5/5) | 2.2 / 1.4 |
| DJI Mini 3 | 0.861 ± 0.051 | 0.909 | −0.048 ± 0.049 (1/5) | 1.3 / 1.9 |
| Betafpv air75 | 0.271 ± 0.088 | 0.486 | −0.215 ± 0.074 (0/5) | 2.5 / 14.2 |
| DarwinFPV cineape20 | 0.388 ± 0.078 | 0.502 | −0.114 ± 0.057 (0/5) | 1.4 / 14.4 |
| **All 15 recordings** | **0.641 ± 0.044** | 0.598 | +0.043 ± 0.030 (5/5) | **3.3 / 8.3** (−4.9 ± 0.8) |

What it means:
- **For the demo's drone class, the CNN finder is far better.** The DJI Mini 2 is boxed 93% of the time instead of 51%, in every seed, with the existing GRU and detector. The Tello gains +0.23.
- **Overall it's also a bit better:** more time boxed (+0.04) and 60% less box-on-nothing time. It's worse on the small FPV drones, which the demo doesn't fly.
- This fits E7: the CNN finds the Mini 2 in almost twice as many windows as Phase 1 (5,374 hits against 2,900), and the GRU accepts about 96–97% of either.
- The CNN 1-box pipeline's headline validation numbers, scored November 28 with fixed settings, are 0.533 voted recall at 6.0 false alarms per minute. Phase 1 gives 0.535 at 6.4. On the application's metric they're level.
- **Risks before using it in the demo:**
  - The CNN learned FRED's 1280×720 view (input downscaled to 640×360), and the SilkyEvCam is probably 640×480, so it may not transfer. The Phase 1 grid has the same issue at a smaller scale.
  - The CNN needs a second model file loaded.
  - It costs 33 ms per window on CPU, which is still well under 250 ms.
- **Decision for Max and Chris:** run the demo on the CNN finder (`src/finder_cnn.py`, `runs/fred-detector-phase3/seed_0.pt`) if it works on Max's live camera, and fall back to Phase 1 if it doesn't. If the video shows the CNN pipeline, the application has to describe the pipeline the video shows. The CNN 1-box validation numbers above (53%, 6.0 per minute) are measured and could replace the Phase 1 ones (54%, 6.4 per minute). Don't mix the two.

Files: `runs/demo-replay-cnn.json`.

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
- ~~So the fix is about box size or retraining, not about the drones.~~ **E13 below tested the box-size explanation, and it fails:** growing the boxes adds events but doesn't improve separation. The fix that works is retraining on CNN boxes (E6).
- The CNN's confidence carries information the GRU lacks (acceptance rises with it), which is the case for fusion (E4).
- For the demo with the DJI Mini 4K, the GRU-on-CNN gap barely matters: DJI-class drones are accepted at 87–97% either way.

Files: `runs/finder-misses.json`.

## E3–E6, E10. Scorers on validation boxes

The regression check passed: every baseline reproduces the earlier runs exactly (CNN 1 box 0.533 / 5.99, CNN 3 boxes 0.648 / 35.4, Phase 1 0.535 / 6.44).

**A caveat on reading these numbers.** The planned threshold rule passes 2% of the out-of-fold training negatives. On CNN boxes that's far stricter than the GRU's own threshold: 2.6–7.9 against −0.1 to 0.9 at 3 boxes. So E3 to E6 run at about 1–6 false alarms per minute, against the baseline's 13–49, and their recall falls with it. A recall comparison between them mixes the model with the threshold. **AUC doesn't depend on the threshold, so it's the fair comparison between scorers.**

AUC, hits against misses on the same boxes, 5 seeds, with the paired difference to the baseline GRU:

| Scorer | CNN, 1 box | CNN, 3 boxes |
|---|---|---|
| baseline GRU | 0.872 ± 0.010 | 0.851 ± 0.020 |
| CNN confidence alone | 0.760 (−0.112, 0/5 higher) | 0.873 (+0.023, 4/5) |
| E4 fusion (GRU + CNN) | 0.894 (+0.022 ± 0.007, 5/5) | 0.918 (+0.068 ± 0.018, 5/5) |
| **E6 retrain** | 0.913 (+0.041 ± 0.010, 5/5) | **0.936** (+0.085 ± 0.022, 5/5) |
| **E6 finetune** | **0.916** (+0.044 ± 0.014, 5/5) | 0.934 (+0.083 ± 0.023, 5/5) |
| E10 CfC + memory | 0.872 ± 0.006 | 0.864 ± 0.022 |
| *Phase 1 boxes, baseline GRU (the application)* | *0.931 ± 0.011* | |
| *Phase 1 boxes, CfC + memory* | *0.910 ± 0.004* | |

At each scorer's planned threshold, mean of 5 seeds:

| Setup | Recall | False/min | 3-of-4 vote: recall / false/min | Spatial vote: recall / false/min |
|---|---|---|---|---|
| **Application: Phase 1, 1 box, baseline GRU** | 0.606 | 12.9 | **0.535 / 6.4** | 0.356 / 4.6 |
| CNN 1 box, baseline GRU | 0.626 | 13.1 | 0.533 / 6.0 | 0.493 / 2.4 |
| CNN 3 boxes, baseline GRU | 0.714 | 48.9 | 0.648 / 35.4 | 0.596 / 10.7 |
| CNN 3 boxes, E4 fusion | 0.567 | 8.4 | 0.476 / 5.1 | 0.455 / 2.7 |
| CNN 3 boxes, E6 retrain | 0.641 | 10.1 | 0.543 / 6.1 | 0.516 / 3.3 |
| **CNN 3 boxes, E6 finetune** | **0.647** | **9.6** | 0.548 / 5.8 | **0.522 / 3.3** |
| CNN 3 boxes, E3 recalibrated | 0.470 | 6.3 | 0.380 / 3.1 | 0.366 / 1.7 |
| Phase 1, 1 box, CfC + memory | 0.597 | 15.5 | 0.520 / 9.3 | 0.346 / 7.1 |

CNN 3 boxes with the fine-tuned GRU, paired against the application:
- **Per window:** recall +0.041 ± 0.022 (5/5 higher) at fewer false alarms (9.6 against 12.9 per minute, lower in 4/5). Better on both counts.
- **3-of-4 vote:** level. Recall +0.013 ± 0.032 (2/5 higher), false alarms −0.6 ± 2.6 per minute.
- **Spatial vote, against the application's 3-of-4 vote:** recall −0.013 ± 0.032 (2/5 higher), false alarms **−3.2 ± 2.5 per minute, lower in 5/5**.

What it means:
- **E6, the GRU trained on CNN boxes, is the fix that works.** It recovers the AUC the GRU lost on CNN boxes, in every seed. Fine-tuning for 10 epochs is as good as retraining for 40, and it's steadier: retrain seed 4 blew up at epoch 29 (loss 3.1) and recovered by epoch 40.
- **Fusion helps the original GRU, but less than retraining it.** Fusing with the retrained GRU wasn't in the plan.
- **E3 (recalibration alone) only moves the operating point.** Its AUC equals the baseline's by definition.
- **The spatial vote shows something about the any-box vote.** On Phase 1 boxes it cuts voted recall from 0.535 to 0.356. Phase 1's single box often jumps between the drone and clutter, so the any-box vote has been confirming drones partly with alarms on *other* objects. On CNN boxes the spatial vote loses much less recall (0.648 → 0.596 at 3 boxes) and removes 70% of the false alarms. The 3-of-4 number in the application counts that cross-object support. It's a true description of the rule as written, but the spatial vote is the more honest number to quote for "the same object confirmed".
- **CfC + memory on real Phase 1 boxes:** AUC 0.910 against the GRU's 0.931. Voted recall is −0.015 ± 0.022, with +2.9 ± 2.4 more false alarms per minute. This matches FINDINGS: the GRU still leads. On CNN boxes the two are level (0.872 against 0.872).
- **Selection caveat.** About 14 setups were each scored once on validation. "CNN 3 boxes + fine-tune + spatial vote" was picked after seeing them all, so its validation numbers are optimistic. Confirm it on the test split once Max agrees the models are frozen, or on new recordings.

Files: `runs/finder-fusion.json` (all seeds, thresholds and fusion weights), `runs/finder-fusion-gru/` (E6 weights and loss curves), `runs/finder-fusion-cache/` (boxes and packets).

## E13. Growing small CNN boxes to 48 px for the GRU's input: no gain

This used the baseline GRU at its own threshold. The boxes and hit labels are unchanged; only the packets come from the grown box. 85% of CNN boxes were under 48 px on at least one side. Paired by seed:

| | AUC | 3-of-4: recall / false per min | Spatial: recall / false per min |
|---|---|---|---|
| 1 box, original boxes | 0.872 | 0.533 / 6.0 | 0.493 / 2.4 |
| 1 box, grown | 0.868 (−0.004 ± 0.003, 0/5 higher) | 0.542 / 7.4 (+0.009, +1.4) | 0.498 / 2.8 |
| 3 boxes, original boxes | 0.851 | 0.648 / 35.4 | 0.596 / 10.7 |
| 3 boxes, grown | 0.849 (−0.001 ± 0.004, 1/5 higher) | 0.662 / 42.8 (+0.014, +7.4) | 0.609 / 13.5 |

**What it means:** more events raise every score, so recall and false alarms both go up and separation doesn't improve. E7's "too few events" explanation is wrong as the main cause. The GRU rejects small FPV drones in CNN boxes because it never trained on boxes like them. Retraining on CNN boxes (E6) fixes that, with +0.04 to +0.08 AUC. Don't grow the boxes.

Files: `runs/finder-grow.json`.

## E9. Latency (on AC power, nothing else running)

One validation recording, 426 windows after warm-up, 4 CPU threads:

| Path | Mean | 95th percentile | Max |
|---|---|---|---|
| **Phase 1 finder + GRU (the demo)** | **11.5 ms** | **15.1 ms** | 26.0 ms |
| CNN finder + GRU, CPU | 32.8 ms | 37.1 ms | 44.2 ms |
| CNN finder + GRU, GPU | 27.8 ms | 32.4 ms | 39.7 ms |
| Tracker step (30 Hz; budget 33 ms) | 0.10 ms | 0.16 ms | 0.45 ms |

- **Everything fits the 250 ms budget with a margin of 6× or more,** including the CNN on the CPU alone.
- On battery with the GPU busy, the same paths took 3–4× longer (Phase 1 at 47 ms mean, CNN on CPU at 124 ms with a 283 ms max). **Run the demo plugged in.**
- These are this laptop's numbers. Max's machine has to be measured on its own, which is already in his handoff.

Files: `runs/bench-latency.json`.

## For Max (after December 1)

1. Review `src/finder_fusion.py` (E6 trains a `time_gru` on CNN boxes; your call whether it becomes an arm), `src/tracker.py`, `src/demo_replay.py`, `src/train/event_detector_folds.py`, and the `device` argument added to `src/finder_cnn.py`.
2. Decide whether "CNN 3 boxes + fine-tuned GRU + spatial vote" is worth confirming on the test split.
3. The 2-fold split gave unequal folds (AP50 0.63 against 0.76). A split balanced by detector difficulty, or 3 folds, would give fairer out-of-fold boxes.
4. Growing small CNN boxes was tested (E13) and doesn't help. Retraining on CNN boxes is the route.
