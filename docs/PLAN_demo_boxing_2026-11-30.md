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

## Speed check (E16)

The same replay, timing each tracker step: the mean and 95th percentile per step for "fast", against the 11.1 ms budget.

## Not in scope

The finder, the GRU, the vote, thresholds and training. Data and training are Max's lane (`docs/HANDOFF_to_max_2026-11-30.md`).
