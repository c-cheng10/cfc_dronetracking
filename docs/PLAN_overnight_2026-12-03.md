# Plan, overnight December 3, 2026: E18 (sequential alarm) and E19 (blade-frequency auxiliary target)

Pre-registered before any result: every constant below is fixed here, and committed before the code that produces a number runs. Both experiments came out of Max's review of the endgame design (two cheap steps "worth taking now"); Max agreed to E19 on December 2. Branch `overnight-2026-12-03`, local only.

**Hard stop: 7:00 AM.** Training stops taking new seeds at 6:30. Every process is killed at 6:58 by a watchdog. Whatever finished is reported; anything unfinished is reported as unfinished, never extrapolated.

**Validation caveat, for both:** Phase 3 validation has been scored about 30 times across experiments. Each setting here is still scored once, but a clean confirmation needs data we haven't seen: our own outdoor recordings, or the closed test split, which stays closed.

## E18: sequential-test alarm instead of the 3-of-4 vote

The alarm decision today: a window alarms when its GRU score passes the seed's threshold θ, and a box is confirmed when at least 3 of the last 4 windows alarmed (any box). E18 replaces the vote with per-track accumulated evidence (a CUSUM).

- **Data:** the `finder_fusion` caches. CNN finder, **1 box per window** (the demo setting). Detector seed N is paired with `time_gru` seed N (`runs/phase3-2026-11-24/lr0.01/time_gru`). Calibration uses `train_oof_seedN` (2-fold detectors, so no recording's boxes come from a detector trained on it). Scoring uses `val_seedN`. No model is retrained.
- **Window score:** the frozen GRU logit s; θ_N from `seed_N.json`, unchanged.
- **Tracks:** proposals in time order within a recording. A proposal joins the live track whose last box centre lies within 64 px × lag, where lag is the number of windows since that track's last box (1 or 2). It takes the nearest such track; otherwise it starts a new one. A track ends after 2 windows with no box.
- **Evidence:** e = clip(s − θ, −4, +4). Per track, S = max(0, S + e), starting at 0. A proposal is **confirmed** when its track's S ≥ h after adding its own e.
- **h, matched:** per seed, the smallest h on a grid from 0 to 40 in steps of 0.05 at which the CUSUM's false confirmations per minute on `train_oof` are no higher than the 3-of-4 vote's on the same `train_oof` windows. This is the primary setting. **h at 1 per minute:** the smallest h giving at most 1.0 false confirmation per minute on `train_oof` (secondary).
- **Baselines, on the same windows:**
  - the 3-of-4 any-box vote (the application rule);
  - the spatial vote (`finder_fusion.spatial_vote`), reported for reference.
- **Metrics on validation** (`finder_fusion.summarise` definitions):
  - voted recall;
  - voted false alarms per minute;
  - **time to alarm.** Drone segments are the ground-truth windows of one drone index with gaps of no more than one window. Report the share of segments confirmed at least once, and the median time in seconds from a segment's first window to its first confirmed window, over the confirmed segments.
- **Primary:** voted recall at h_matched minus the 3-of-4 vote, paired by seed; and the median time to alarm, paired. False alarms per minute on validation are reported next to them, because matching happens on training. If they rise on validation, that is reported as it is.

## E19: blade frequency as an auxiliary GRU target

- **Question:** does also predicting the rotor's blade-pass frequency make the GRU a better drone/background classifier, especially on sparse drones?
- **Data:** FRED Phase 3 at its original resolution (the cached packets in `runs/window-cache`): 22 training recordings, 15 validation.
- **Deviation from Max's suggestion:** he proposed converted FRED (`silky-t1`). That conversion isn't on this laptop, and building it doesn't fit before 7:00. The question is the same; the data is the original recordings.
- **Labels, free:**
  - Every Phase 3 window row already holds the Phase 1 FFT's `peak_hz` and prominence (`score`).
  - The auxiliary target is used only on drone windows (label 1) with 150 ≤ `peak_hz` ≤ 1000 and `score` at or above the median `score` of those training windows, so it's used only where the FFT clearly sees a rotor.
  - The target is z-scored log(`peak_hz`), using the mean and std over the masked training windows.
- **Model:** `time_gru` (PacketGRU, 2 inputs, 38 hidden) plus a linear head (76 → 1) on the same pooled mean and peak hidden states the readout uses. The saved `seed_N.pt` holds only the PacketGRU weights, so it loads anywhere `time_gru` does. The head is saved separately.
- **Arms:** `aux` (loss = weighted BCE + 0.5 × MSE on the masked windows of each batch) and `control` (the same fine-tune with weight 0).
- **Training, both arms, identical:**
  - start from `time_gru` seed N;
  - 10 epochs, AdamW at 0.001, batch 128, gradient norm clipped at 1;
  - BCE `pos_weight` as in `src/train/packets.py`;
  - the original count statistics;
  - last epoch kept;
  - seeds 0–4, run on CUDA;
  - threshold at 2% of the training negatives (`tune_threshold`).
- **Primary:** validation AUC, `aux` minus `control`, paired by seed.
- **Secondary:**
  - (a) validation AUC and recall with every window's events thinned to 15% (our 10 m drone's yield; a fixed RNG, the same thinned windows for both arms);
  - (b) the CNN pipeline: voted recall and false alarms per minute on the `finder_fusion` caches, 1 box, each model with its own threshold, 3-of-4 vote;
  - (c) diagnostic only: `aux`'s median absolute frequency error in Hz on masked validation windows.
- **Order if time runs short:** seeds in order 0, 1, 2, 3, 4, alternating arms per seed, so every finished seed is a paired one.

## Not in scope

- The frozen application pipeline: nothing here changes `live_demo` defaults or the 6069 numbers.
- The test split stays closed.
- No push without Chris saying so.
