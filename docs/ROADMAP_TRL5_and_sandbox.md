# Roadmap after December 8: TRL 5 by March 10, then the sandbox (July 26, 2027)

Chris, December 7, 2026. This collects every fix and feature we've discussed into one plan. The 6069 draft (`docs/application/6069_draft_2026-12-06.md`) points here from its plan and improvements boxes.

**Rules for this plan:**
- Nothing here is part of today's configuration. The 6069 describes today's system and attests to it; this file is the future.
- An item becomes a **commitment** (in a 6069 "improvements" box) only where both of us confirm it. Every other item is a **plan** that ships only if it passes its gate.
- Each gate is tested on recordings the change was not tuned on. FRED validation has been scored about 30 times, so our own unseen sessions are the arbiter. The test split stays closed.
- Order matters: **range first.** Warning time is set by range (about 13 m today, so about 21 s before a drone at 50 km/h is in view), not by the 1 s confirmation.

## Phase A: TRL 5, December 9 to March 10, 2027

**TRL 5 pass criteria** (6069 section 1.5; one node, daylight, urban sites not used in training):
1. Confirm a moving DJI Mini 4K at 25 m or more.
2. At most 6 false alarms per hour on drone-free recordings from two new sites, at the same threshold as (1).
3. 90% of confirmations within 10° of GPS bearing.

| # | Work | Why | Gate (adopt only if) | 6069 field |
|---|---|---|---|---|
| A1 | **Our own data:** labelled flights at 5–30 m (passes and hovers, midday and late afternoon), synced flight logs, plus drone-free hours at 3 or more sites (streets, rooftops, birds where possible) | The models were trained on FRED; our camera gives about 15% of FRED's events per pixel on a far drone. This is the blocker for every criterion | — | 1.1 (a), 1.5, 2.1.3 |
| A2 | **Fine-tune the CNN, then the GRU** on A1. Start from the thinned, look and frequency GRUs (look: +0.100 AUC on FRED made to look like our camera; frequency target E19: +0.012 thinned AUC) | The CNN boxes our drone in 30–73% of drone windows; the GRU rejects most of the rest at FRED's threshold | Beats the current pair on held-out sessions, paired over seeds | 1.1 (a), 1.5 |
| A3 | **Per-site threshold calibration:** about 60 s of empty scene at setup sets the GRU threshold for a target false-alarm rate. `live_demo --calibrate` and `--gru-threshold` | A threshold giving 1 false alarm per minute at one site gave 4 to 6 at another (December 5) | Meets criterion 2 at a second site it wasn't calibrated on | 1.1 (b), 1.4, 3.1.4 |
| A4 | **Sequential alarm** (CUSUM per track) instead of the 3-of-4 vote | E18 on FRED: +0.049 recall, about 0.15 s faster, same false alarms; Max's histogram version lost to the vote (`docs/NOTE_to_max_sequential_2026-12-03.md`) | Beats the vote on our held-out sessions at equal false alarms | 2.1.12, 3.1.6 |
| A5 | **Blade-pass check in the alarm** (second evidence term, or a veto) | It fired in 28 windows the GRU missed (December 1 replays). It's logged, not used | Its false-alarm rate on drone-free hours is acceptable | 2.1.14 |
| A6 | **Bearing calibration:** heading from two landmarks or a compass, recorded at setup | Criterion 3; the 15° spread on December 6 is likely GPS and heading error (our estimate) | 90% within 10° at 5–25 m | 1.4, 1.5 |
| A7 | **Cursor on Target tested with a TAK client** (ATAK or WinTAK), over wired Ethernet | 3.1.1: +20 protocol points, and the "basic integration" level (50). Also one display for all nodes, which cuts the 3.2 operator counts | A TAK client shows live tracks from a replay and from the camera | 3.1.1, 3.2, 6.2 |
| A8 | **Privacy mode:** keep only alarm records and the events inside alarm boxes; optional static masks over windows of occupied buildings | 6.8 can then promise more than "video off" | Code exists and is tested | 6.8, 2.1.14 |
| A9 | **Light and hover:** midday hover tests; bias and iris settings per light level | On December 5 (4:17 PM) a hovering drone past about 2 m left almost no events | Hover confirmed at 10 m or more in daylight | 2.1.2 |
| A10 | **TRL 5 field test, early March:** one node, two new urban sites, criteria fixed in writing beforehand | Turns TRL 4 provisional into TRL 5 | All three criteria met | 1.5 |

## Phase B: sandbox readiness, March 11 to July 2027

| # | Work | Why | Gate | 6069 field |
|---|---|---|---|---|
| B1 | **Streaming GRU:** keep the hidden state across windows and update as events arrive, so a decision can come at any time instead of every 0.25 s on fixed 0.5 s windows | A fixed window is too short for a sparse far drone and too long for a fast close one. Streaming should make close drones faster and far drones longer-range | Faster median confirmation and equal or better recall at equal false alarms, re-scored in full | 2.1.12, 3.1.6, 3.2.2, 4.1 |
| B2 | **Target-following boxes** for fast crossers and FPV drones | At 50 km/h a drone moves about 7 m per 0.5 s window and its events smear; FPV racers are our weakest types (10% and 24% confirmed on FRED) | FPV recall up on held-out data | 2.1.1, 2.1.10, 3.1.6 |
| B3 | **Several drones at once:** score the top 3 proposals, with confirmation per track (the sequential alarm is per track already) | Swarms (2.1.8, 3.1.5). Today 3 boxes raise false alarms about sixfold (6.0 to 35.4 per minute on FRED), so it waits on A1 to A3 | False alarms stay within criterion 2 with 3 boxes; a two-drone recording confirms both | 2.1.8, 3.1.5 |
| B4 | **Second camera node:** two bearings give a position, sent to one TAK display | 2.1.13 mesh, 3.2 positions | Bought and tested before the sandbox | 2.1.13, 3.2 |
| B5 | **Edge computer and battery:** Jetson-class board, measured latency; battery runs that keep up (on December 4 on battery the loop fell to 135 ms per window) | Mobility, 3.1.4, 6.3 | 95% of windows under 250 ms on battery for a full test day | 3.1.4, 6.3 |
| B6 | **Longer lens option** (16 mm) for street corridors | Pixels on target ×2 down a street at the cost of field of view | Range gain measured | 3.1.8 |
| B7 | **Night and dusk test** | 2.1.2 claims daytime only | Measured, then claimed or not | 2.1.2 |
| B8 | **Sandbox admin:** incorporate a Canadian corporation before July 26 (an adult incorporates and directs while we're under 18), IP assigned to it, shareholders' agreement; liability insurance certificate two weeks before; final test plan one month before | DIR prize eligibility (Guide MC-1, MC-2); 6069 terms 9.9 and 9.14 | — | 9.9, 9.14 |

## Phase C: growth (the 6069's Section 4)

- **2 years:** 1280 × 720 sensor and a longer lens (range ×2 to ×4); our multi-site data (false alarms per hour ÷10); multi-node positions; CoT in use with TAK.
- **5 years:** class from rotor frequency; pan-tilt node (area per node ×4); city-scale shared tracks; acoustic cueing for drones hidden behind buildings (3.1.9).
- **10 years:** neuromorphic processors, power per node ÷100, permanent CCTV-like nodes that store no images.

## Done before December 8 (for reference)

Live demo with reader thread and lag fix (8.8 s to 0.56 s); CNN finder; display tracker; focus, iris and bias tools; alarm beep; Cursor on Target sender (tested only against a local listener); December 1, 5 and 6 recordings; E18 and E19 on FRED.
