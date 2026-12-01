# Plan, November 30, 2026: tighter, faster demo boxes (fixed before scoring)

Scope: **display only**. The alarm decision (finder, then GRU, then the 3-of-4 vote) is frozen, so the application's numbers don't change. Only what the tracker draws changes.

## The problem (from `docs/RESULTS_overnight_2026-11-29.md` and Max's replay)

- An alarm box covers the drone's whole path over 0.5 s, so its centre lags the drone by about 0.25 s of motion, and it's as wide as the path.
- The tracker keeps the alarm box's size forever, updates at 30 Hz, and searches a fixed 25 px around the prediction. A fast drone outruns that.

## E15: rule "fast" against rule "handoff" (`src/tracker.py`)

Rule "fast", all constants fixed here, before any score:
1. **Snap on alarm.** A new track, or a linked alarm whose box doesn't contain the track's centre, takes its centre and size from the last 33 ms of events inside the alarm box. It doesn't keep the swept box. Velocity is reset to 0 on a snap.
2. **About 90 Hz.** A step every 11,111 µs (3 per 33 ms frame), each on the events of the last 33,333 µs.
3. **Robust centre.** The median of the events in the search region, through the same alpha-beta filter (0.5, 0.1).
4. **Size from events.** For each axis, half-size = (80th percentile of |event − median|) / 0.8, smoothed 0.7 old + 0.3 new. It's clamped between 6 px (full side) and the size of the last alarm box.
5. **Speed-aware gates.**
   - The search region is the box grown by 25 px + 0.5 × |velocity| × dt.
   - The alarm link radius is 50 px + |velocity| × 0.25 s.
6. **Unchanged:** dropping a box with fewer than 5 events, the 1 s alarm timeout, coasting, and the trail.

**Scoring:** `src/demo_replay.py`, Phase 3 validation, 5 seeds paired, both finders:
- Phase 1, 1 box;
- CNN, 1 box, detector seed N with GRU seed N.

Displays: "alarms only", tracker "handoff" and tracker "fast". Everything is scored on the same 33,333 µs grid against the nearest annotation.

| Metric | Definition |
|---|---|
| on-drone (existing) | the share of annotated drone-steps with a shown box centre inside the drone box grown by 25 px |
| off-drone (existing) | seconds per minute of shown boxes whose centre is in no grown drone box |
| **IoU** (new) | the mean, over annotated drone-steps, of the best IoU of any shown box with the drone box (0 if none) |
| **centre error** (new) | the median distance in px from a covered drone's centre to its covering box centre |

**Primary:** IoU, fast minus handoff, paired by seed, for each finder. **Secondary:** on-drone, off-drone and centre error. Each is reported once, whatever it shows. Nothing is tuned on validation; if "fast" loses, it's reported as a loss.

## E15b (added after E15's Phase 1 result, before its CNN result was read)

**E15, Phase 1** (commit aea99be with the encoding fix, `runs/demo-replay-e15-phase1.json`):
- "fast" lost the primary metric. IoU was 0.105 against 0.200 (−0.095 ± 0.003, 0/5 higher).
- Its centre is closer: 3.8 px against 4.2.
- It shows off-drone boxes for 6.0 s per minute against 8.3, and on-drone is +0.006 (5/5).

So the event-spread size is too small. Fix, calibrated on **training** recordings only:
- **Calibrate.** `python -m src.tracker --calibrate OUT` starts rule "fast" on the ground-truth box of each Phase 3 training recording's longest track, follows it on events alone, and takes, per axis, the median of (labelled side / raw event-spread side) over steps where the track centre lies inside the labelled box. The pooled gain is the median of the per-recording medians.
- **Apply.** Rule "fast" multiplies the event-spread size by that gain (`SIZE_GAIN`), then clamps as before. Nothing else changes.
- **Score once.** The E15 replay is run again with the gain, for both finders, and scored once. Primary metric: IoU, fast minus handoff, paired.

## Speed check (E16)

The same replay, timing each tracker step: the mean and 95th percentile per step for "fast", against the 11.1 ms budget.

## Not in scope

The finder, the GRU, the vote, thresholds and training. Data and training are Max's lane (`docs/HANDOFF_to_max_2026-11-30.md`).

## Results (scored once each; logs in `runs/demo-replay-e15*-{phase1,cnn}.log`)

| Display | Finder | IoU | on-drone | off-drone s/min | centre error |
|---|---|---|---|---|---|
| `handoff` | Phase 1 | 0.200 ± 0.006 | 0.598 | 8.26 | 4.2 px |
| `fast` E15 (gain 1) | Phase 1 | 0.105 ± 0.003 | 0.604 | 6.03 | 3.8 px |
| `fast` E15b (gain 1.83, 3.70) | Phase 1 | **0.323 ± 0.009** | 0.602 | **5.99** | 3.8 px |
| `handoff` | CNN, 1 box | 0.294 ± 0.018 | **0.641** | **3.31** | 4.0 px |
| `fast` E15 | CNN, 1 box | 0.134 ± 0.008 | 0.632 | 5.89 | 3.7 px |
| `fast` E15b | CNN, 1 box | 0.315 ± 0.018 | 0.631 | 5.92 | 3.8 px |

Paired, fast E15b minus handoff:

| Finder | IoU | on-drone |
|---|---|---|
| Phase 1 | +0.123 ± 0.004 (5/5) | +0.004 (5/5) |
| CNN | +0.021 ± 0.001 (5/5) | −0.010 ± 0.008 (0/5) |

- **Decision:** the live demo uses `fast` with the Phase 1 finder and `handoff` with the CNN finder.
- **Caveat:** the CNN's alarm boxes are already tight, so on the CNN `fast` gains little IoU and its snap step sometimes re-centres onto clutter, which is why off-drone time rises.
- **Speed (E16):** the `fast` step is 0.19 ms mean, 0.58 ms at the 95th percentile, against an 11.1 ms budget.
