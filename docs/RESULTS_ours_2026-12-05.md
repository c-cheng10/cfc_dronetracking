# The models on our own footage, December 5, 2026

Max with Claude Code, overnight. The first test on our camera's own labelled footage: runs 2 and 3 of December 4, with Max's boxes (`experiments/labels/20261204-151756*`), checked against the events and the synced flight log (`docs/HANDOFF_2026-12-04.md`). Nothing here trains on this footage.

## What counts as drone and background

`src/eval_ours.py`, categories fixed before any model was scored:
- **Drone:** a run-3 window in flight, labelled in at least 12 frames, whose label box (widened by half its side) holds at least 50 events and is at least 2× denser than the ring around it. In other words, the events show something at Max's box: 195 windows, 49 s, mostly from 700 s on, when the drone was low.
- **Unseen:** labelled, but the events show nothing at the box: 2,956 windows (12.3 minutes). Above about 1 m the event camera recorded nothing of the drone (below, "Box offset"), so these count as neither drone nor background.
- **Background:** run 2's kept stretches (before the flight) and run 3 before takeoff: 14.7 minutes of downtown under the overpass, in the rain, with people and LED lights.

Each window goes through the live pipeline at 640×480 (`src/evt3.py` reads the `.raw` without OpenEB): the CNN's top box, the GRU's score, the box FFT.

## Results

| Models | CNN boxes the drone | GRU fires on it (FRED threshold) | Median GRU score on the drone | GRU false alarms on background |
|---|---|---|---|---|
| Original (live demo) | 12% | 0% | −9.2 | 0.14 per min |
| Thinned CNN + thinned GRU | 30% | 0% | −5.4 | 0.07 per min |
| Thinned CNN + frequency GRU | 30% | 0% | −4.6 | 0 per min |
| Thinned CNN + look GRU (new) | 30% | 0% | −3.7 | 0.20 per min |

With FRED's thresholds nothing confirms the drone: not the GRU, the 3-of-4 vote, E18 or the box FFT. Our background is quiet, though (the vote never fires on it), so the fair question is whether a threshold set on our own background separates the drone. `src/eval_ours_threshold.py` sets the GRU threshold on run 2's background and tests it on run 3's drone windows. The AUC compares the GRU scores of boxes on the drone with background boxes; intervals resample 2 s blocks.

| Models | Drone boxes vs background boxes, AUC (95% interval) | Drone windows caught at 1 false alarm/min | at 4/min |
|---|---|---|---|
| Original | 0.43 (0.32–0.54) | 0.5% | 3.1% |
| Thinned | 0.63 (0.54–0.72) | 3.6% | 7.2% |
| Frequency | 0.65 (0.56–0.74) | 6.2% | 8.7% |
| Look | 0.53 (0.45–0.60) | 2.1% | 5.1% |

- **Each FRED fine-tune moved our drone's scores the right way:** the original GRU separates our drone from our background worse than chance, and thinning brings it to 0.63.
- **No model is usable on our camera yet:** at one false alarm a minute, the best catches 6% of drone windows.
- **The first bottleneck is the CNN.** It boxes the drone in 30% of drone windows at best, so the GRU never sees the drone in the other 70%.

## The look GRU: better on FRED, worse on ours

`src/train/look_gru.py` fine-tunes `time_gru` on converted FRED with each thinned version also given, at random, bursts (on 40–320 ms, off 10–90 ms) and runs of one polarity (3–12 events). Those are the two traits that, after the event yield, separated our far drone from FRED's (`docs/LIVE_DEMO_RESULTS_2026-11-30.md`). Settings were fixed before any result; `runs/silky-t1/look-gru`.

On FRED validation made to look like our camera (15% of the events, bursts of 160/90 ms, runs of 8), against `thin-gru`, paired over 5 seeds: AUC 0.792 → 0.891 (+0.100 ± 0.033, 5/5), recall 0.207 → 0.310 (5/5), with 1.0 more false alarm per minute. As recorded, AUC is unchanged (0.982).

On our footage it raised background scores (median −7.0 → −4.1) about as much as drone scores (−5.4 → −3.7), so separation fell to 0.53. The likely reason: bursts and runs of one polarity are how our sensor's events look everywhere (people, LEDs, rain, noise), not something only drones produce. A GRU taught that such windows can be drones then believes it of our background too. So the look GRU isn't adopted. The frequency GRU is the best of the four on our footage, by a margin inside the intervals.

## Box offset (December 5)

Max placed the boxes from the phone overlay, which sat a little off the event view, so a box offset could have hidden the drone from the test above. Checked three ways over the 3,151 labelled in-flight windows of run 3:
- **One shift for every box,** up to 80 px each way in 2 px steps: the best (−26, −24 px) passes the seen test in 6.3% of windows, against 5.9% unshifted and 6.2% for the 99th percentile of all shifts. No shift stands out.
- **Events near the box:** in a square 40 px wider than the box on each side, the median count over 0.5 s is 5 below 1 m, 1 at 1–2 m and 0 above 2 m.
- **Blade-pass peak (270–345 Hz):** searched over the whole frame, above the drone-free windows' 99th percentile, it shows in 7.9% of windows below 1 m, a median 24 px from the box. At 1–2 m it shows in 2.1% and above 2 m in 1.2%, hundreds of pixels from the box, which is the false-peak rate.

So the offset is under about 25 px and doesn't explain the misses. Above 1 m, at about 10 m (box side median 13 px, horizontal distance by dead reckoning up to 12 m), the drone left no trace in the events. On December 1 at the same range the peak showed in 31 of 140 s. The recording can't say whether the drone was out of view or too faint. Differences from December 1: rain, late-afternoon light, the overpass, and focus at the ∞ mark, which on this body is about 30° of ring rotation past the 9 m focus peak.

## December 5 recording: focus fixed

Run 4, `20261205-161704`, recorded at about 4:17 PM ET (sunset 4:40) with focus at the `focus_check` peak and iris f/1.4, default biases. Two flights, synced to their DJI logs by `src/flight_sync.py`, which now uses GPS when the log has a fix: 84.3–379.7 s (it ended in a tree, off screen) and 725.1–782.9 s. Offsets 83.23 s and 723.99 s, within 1.2 s of the clocks; rank correlation of image speed with flight speed 0.67 and 0.82. Distances below are from the takeoff point, which was near the camera but not at it. Background: before takeoff and between the flights, 7.2 minutes. `src/eval_ours.py` handles run 4 (`--recs 20261205-161704`).

**Labels against events** (same seen test as above):

| Box side | December 4: seen / median events near box | December 5 |
|---|---|---|
| 15–25 px | 1% / 0 | 0% / 0 |
| 25–40 px | 0% / 0 | 49% / 44 |
| 40 px and up | 42% / 65 | 86% / 332 |

Overall 43.5% of labelled flight windows are seen, against 6.2% on December 4. For close drones the events per window rose about fivefold.

**Motion matters more than distance.** By the flight log's speed: hovering (under 0.3 m/s) is seen in 32% of windows with a median of 0 events near the box; moving at 1–3 m/s, 71% with 378. Moving at 1 m/s or more, by distance from takeoff: 0–6 m all seen, 6–10 m 71%, 10–15 m 31%, 15–25 m none. Hovers at 4, 10 and 15–19 m left almost nothing. The blade-pass peak shows at the box in 8.4% of windows (21% within 3 m), so the props' 300 Hz flicker barely registers. A likely reason, not tested: in dim light each pixel's photoreceptor responds too slowly to follow 300 Hz, so spinning props look steady and a hovering drone fires nothing, while the body's slower motion still does. A midday hover would test it; `bias_fo` sets the photoreceptor's speed.

**The models on December 5's drone windows** (536 windows; GRU threshold set on run 2's background as above):

| Models | CNN boxes the drone | AUC drone vs run 2 background | Caught at 1 false alarm/min (run 2) | Alarms/min on run 4's own background at that threshold |
|---|---|---|---|---|
| Original | 73% | 0.91 | 49% | 5.7 |
| Thinned | 90% | 0.87 | 43% | 4.3 |
| Frequency | 90% | 0.86 | 39% | 5.0 |

With FRED's thresholds the GRU fires on the drone in 8–12% of windows and the 3-of-4 vote in 2–3%, with no vote alarm on run 4's background. Caught share by distance (original, threshold at 1/min): 0–3 m 40%, 3–6 m 68%, 6–10 m 62%, 10–25 m 44% (9 windows).

- **The camera setup was the main problem.** With focus fixed, the same models that scored 0.43–0.65 on December 4 score 0.86–0.91, and the CNN boxes the drone in 73–90% of windows instead of 12–30%.
- **Thresholds don't transfer between places.** A threshold giving 1 false alarm a minute on run 2 gives 4–6 on run 4's background. Each site needs its own background minutes, or a threshold set on several.
- **Range is still short.** Nothing seen past 15 m, and a hovering drone mostly unseen past about 2 m, in this light. These drone windows are mostly close and moving, so the numbers say little about 10 m and beyond.

## Fine-tune on December 5's first flight

`src/train/ours_gru.py` fine-tunes `thin-gru` (5 seeds, 10 epochs at 0.001, as `thin_gru`) on converted FRED plus our windows, ours repeated to 20% of the draws (8 times). Trained on: flight 1's 426 drone windows (the thinned CNN's box when on the drone, else Max's box) and 807 CNN boxes from 14.7 minutes of background (run 2 and run 4 before takeoff). Held out: flight 2 (100 drone windows) with the 5.8 minutes between the flights (323 boxes), and December 4's run 3 (58 drone windows) with its 1.5 minutes before takeoff (167 boxes). Settings fixed before any result; weights in `runs/silky-t1/ours-gru`.

| Held out | AUC, start → fine-tuned | Caught at 1 false alarm/min, threshold set on each held-out background | Alarms/min on held-out background at the training background's 1/min threshold |
|---|---|---|---|
| Flight 2 (December 5) | 0.903 → 0.947 (+0.044 ± 0.017, 5/5) | 37% → 45% (3/5) | 1.3 → 5.3 |
| Run 3 (December 4) | 0.691 → 0.738 (+0.047 ± 0.034, 5/5) | 2.4% → 1.7% (2/5) | 1.1 → 7.7 |

FRED validation AUC barely moves: 0.982 → 0.977 as recorded, 0.930 → 0.922 thinned to 15%.

- **The ranking improves on both held-out sets, every seed.** At a low false-alarm rate the gain is small: 8 points on flight 2, none on December 4. The thresholds in the middle column are set on the held-out background itself, which flatters both models equally.
- **The fine-tune learned its training background, not background in general.** Its scores on the training background fall, so a threshold set there fires 5–8 times a minute on background it hasn't seen, against about 1 for the starting model. That is overfitting to 14.7 minutes from two places.
- **Not adopted.** The fix is more varied background (several places, times and light) and a second recording session to hold out, not more epochs on this one.

## Limits

- **Small and narrow positives:** 195 drone windows, 58 of them with the CNN's box on the drone, in 29 blocks of 2 s, from one flight, mostly below 1 m and late in the flight. The intervals are wide.
- **The far case is missing:** nothing here tests 10–30 m, where the December 1 misses were.
- **Background:** under one overpass, in rain. Other places will differ.

## What next

1. **Record with the drone in the event camera's view.** Aim the camera where the flights will be, and check on the record-only view (or the label tool with a 200 ms window) that the drone shows before flying the shots. Fly 5–30 m in the open, where the flight log gets GPS. Every window then has a labelled distance, and boxes can come from the log.
2. **The CNN:** with labelled windows from our camera, fine-tune the detector on our own frames. It's the first stage to fail here, at 30% boxed.
3. **Then the GRU,** on our own drone and background windows together, with whole sessions held out for testing.
4. **Keep:** the frequency GRU and thinned CNN as the best current pair, E18 as the alarm rule, and thresholds set on our own background (run 2: GRU −2.55 at 1 false alarm per minute for the frequency GRU).

## Files

`src/evt3.py` (EVT3 reader), `src/eval_ours.py`, `src/eval_ours_threshold.py`, `src/train/look_gru.py`; results in `runs/ours/*_score.json` and `runs/ours/*.json` (per window; `*_dec5.json` for run 4), weights in `runs/silky-t1/look-gru`.
