# Overnight plan, November 29, 2026 (Chris's machine, branch `overnight-2026-11-29`)

Written at 2:30 AM, before any of these experiments was scored. Every setting below is fixed now, and each one is scored once on the Phase 3 validation recordings. The test (challenging) split stays closed. None of this changes the numbers in the application. The GRU retrain (E6) is a new, exploratory arm: it replaces nothing, and it only counts once Max agrees.

All results: 5 seeds, mean ± std, and paired by seed against the baseline. Detector seed N pairs with GRU seed N, as in `src/finder_gru.py`.

## E1. 2-fold detector (`src/train/event_detector_folds.py`)

- The Phase 3 training recordings are sorted by the drone class of their first track, then by name, and assigned alternately to fold 0 and fold 1 (11 recordings each).
- `fold_k/` is trained on the other fold and draws boxes on fold k only.
- Training is unchanged from `src/train/event_detector.py`: 8 epochs (16 gave no gain), seeds 0–4, on CUDA.

## E2. Out-of-fold boxes on the training recordings (`src/finder_fusion.py cache`)

- `src/finder_cnn.py`, unchanged settings (3 frames, min probability 0.1, merge 16 px).
- Inference runs on CUDA for speed.
- 3 boxes per window. The 1-box set is the first (best) proposal of each window.
- Packets are built exactly as in `src/finder_gru.py`.
- Validation boxes come from the existing `runs/fred-detector-phase3` detector, the same one behind the reported CNN results. As a regression check, the baseline scorer must reproduce `runs/finder-gru-cnn.json` and `runs/finder-gru-cnn-1box.json`, up to the CPU-versus-CUDA rounding in the detector.

## Scorers (E3 to E5), each at 1 and 3 boxes

Every threshold uses the existing rule, `tune_threshold`: the lowest threshold that passes no more than 2% of negatives. Here the negatives are the out-of-fold **training** proposals that hit no drone, taken at the same box count.

| Scorer | Score | Threshold |
|---|---|---|
| baseline | Phase 3 `time_gru`, lr 0.01, seed N | its own saved threshold (as reported) |
| E3 recalibrated | same GRU | 2% rule on out-of-fold training proposals |
| CNN only | detector probability (logit) | 2% rule on out-of-fold training proposals |
| E4 fusion | logistic regression on (GRU logit, CNN logit), both standardised, fit on out-of-fold training proposals (label: hit), L-BFGS, no penalty | 2% rule on its training scores |

## E5. Spatial vote, applied to every scorer

A proposal at window w is confirmed when it alarms, and at least 2 of windows w−1, w−2 and w−3 each contain an alarmed proposal whose centre is within 64·j px of this proposal's centre (j is the lag in windows, at full 1280×720 resolution). This is the existing 3-of-4 vote, made to stay on the same object. Both votes are reported.

## E6. GRU trained on CNN boxes (exploratory; needs Max's agreement to count)

The architecture is `time_gru`, with the features and readout unchanged. Training follows the `src/train/packets.py` protocol: batch 128, AdamW, gradient clip 1, BCE with positive weight, last epoch kept, seeds 0–4. It runs on CUDA, which is not bit-identical to CPU.

- Training data: the out-of-fold 3-box training proposals (label: hit at IoU above 0.1). The event-count standardisation uses those proposals.
- Arm **retrain**: from scratch, 40 epochs at lr 0.01, matching the reported GRU.
- Arm **finetune**: starts from `time_gru` seed N, 10 epochs at lr 0.001, keeping the original count statistics.
- Each arm is thresholded with the 2% rule on its own training proposals, at each box count. Both votes are reported.

## E7. Miss analysis (diagnostic only; no setting is chosen from it)

For validation proposals that hit a drone (CNN 1 box, Phase 1 1 box): the share the baseline GRU accepts, by drone class, box area, event count and CNN probability. Quartile bins are taken over all hits.

## E8. Tracker for the live demo (`src/tracker.py`)

This follows the handoff spec (`docs/HANDOFF_from_chris_2026-11-28.md`, corrected at 2:45 AM to match it, before any tracker result):
- Each voted alarm updates the nearest track within 50 px, or starts a new one.
- At 30 Hz, the box is re-centred on the events inside it, grown by 25 px, over the last 33 ms. The box size is kept.
- Constant-velocity smoothing (alpha 0.5, beta 0.1) predicts where to look next.
- A track is dropped after 1 s without a voted alarm. It keeps a 2 s trail and reports azimuth and elevation.

Two event rules, both reported:
- **handoff**: the track is dropped as soon as its box has fewer than 5 events in 33 ms.
- **hold**: with fewer than 5 events, it moves on its velocity and is dropped after 1 s without enough events.

The offline check runs on all 15 validation recordings, using the longest drone track in each. The tracker is started from the ground-truth box at that track's first annotation, with no further alarms and the 1 s alarm timeout off. This measures how far the events alone carry a track. Reported against ground truth at each annotation time while the track is alive:
- seconds followed, as a share of the track's length;
- median centre error in pixels;
- the share of frames with the tracker's centre inside the ground-truth box.

The demo itself is Max's job, and this only tests the module.

## E11. Demo replay: finder → GRU → vote → tracker (added at 2:40 AM, before any E11 code ran)

The demo loop from the handoff, replayed on all 15 validation recordings: the Phase 1 finder at 1 box, `time_gru` seed N at its own threshold, the 3-of-4 any-box vote, then `src/tracker.py` with the handoff rule and the 1 s alarm timeout on. A voted alarm feeds `Tracker.alarm` at its window's end. Steps run at 30 Hz on hot-pixel-filtered events.

At every ground-truth annotation time where a drone is annotated, two displays are scored:
- **tracker**: any live track whose centre lies inside the drone's box, grown by 25 px;
- **alarms only**: the box from the latest voted alarm, shown for 0.25 s after its window ends.

Reported:
- **on-drone time**: the share of annotation times with the drone covered.
- **off-drone box time**: seconds per camera-minute during which a shown box's centre lies inside no ground-truth box (grown by 25 px). The tracker is counted per track.

5 seeds, paired.

## E12. E11 by drone type (added at 3:45 AM, after E11's totals; diagnostic only)

The same replay and metrics, reported per recording and grouped by the drone class annotated in each recording ("mixed" if more than one). This changes no setting. It answers how the demo loop does on DJI-class drones, the class of the demo's DJI Mini 4K.

## E13. Grow small CNN boxes before building packets (added at 3:40 AM, after E7; one setting, scored once)

This tests E7's explanation: that small FPV drones are rejected because tight CNN boxes hold too few events.
- A cached validation CNN box narrower or shorter than 48 px (the Phase 1 cell size) is grown symmetrically to 48 px on that side, clipped to the 1280×720 sensor.
- The grown box is used only to build the GRU's packets and event count. The box's hit label and position are unchanged.
- Scored with the baseline `time_gru` at its own saved threshold, at 1 and 3 boxes, both votes. AUC and votes are paired against the baseline on the original boxes.
- The out-of-fold training boxes aren't used.

## E14. Demo replay with CNN boxes (added at 3:50 AM, after E12 and E7; scored once)

Same replay, metrics and by-type breakdown as E11 and E12. The only change: proposals are the cached CNN validation boxes at 1 box per window (`runs/fred-detector-phase3`, detector seed N), scored by the original `time_gru` seed N at its own saved threshold. Nothing is retrained or re-tuned: this is the "CNN, 1 box" setup already scored in E3–E6.

Primary comparison: the share of time the DJI Mini 2 is boxed with the tracker, CNN against Phase 1, paired by seed. All types and off-drone box time are also reported.

Known risk, not tested here: the CNN learned FRED's 1280×720 view, and the SilkyEvCam is probably 640×480.

## E9. Latency (`src/bench_latency.py`)

Time per 0.5 s window on this laptop, mean and 95th percentile over one validation recording:
- Phase 1 finder, packets and GRU, on 4 CPU threads.
- CNN finder, on CPU and on CUDA.

The live budget is 250 ms per window.

## E10. CfC on real finder boxes (Chris's lane, if time allows)

Phase 3 `time_mmcfc` at lr 0.003 (its best rate), using its own thresholds. It runs through the baseline scorer on Phase 1 1-box and CNN 1-box proposals, paired by seed against `time_gru`. Inference only.
