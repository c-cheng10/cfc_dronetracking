# Results, overnight December 3, 2026: E18 (sequential alarm) and E19 (blade-frequency auxiliary target)

- **Plan:** `docs/PLAN_overnight_2026-12-03.md`, committed (37ad113) before any code produced a number.
- **Code:** `src/alarm_sequential.py`, `src/train/blade_aux_gru.py` (fc91903).
- **Run:** 02:00–02:09 on Chris's laptop (RTX 4060 laptop GPU), well inside the 7:00 hard stop. Every setting was scored once, 5 seeds paired.
- **Caveat for both:** Phase 3 validation has now been scored about 30 times across experiments. These are honest single scorings, but confirming them needs unseen data: our own outdoor recordings, or the closed test split.

## E18: sequential-test (CUSUM) alarm instead of the 3-of-4 vote

**Setup:**
- CNN finder, 1 box per window, frozen `time_gru` (detector seed N with GRU seed N), no retraining.
- Per track: S = max(0, S + clip(score − θ, −4, 4)). A box is confirmed when S ≥ h.
- h is set on the 2-fold training boxes (`train_oof`) to match the 3-of-4 vote's false confirmations per minute there (**matched**), or to at most 1 per minute (**1/min**).
- The 3-of-4 vote on these windows reproduces the application's CNN numbers (53% voted recall, 6.0 false alarms per minute).

**Validation, mean ± std over 5 seeds:**

| Rule | Voted recall | False alarms/min | Drone segments confirmed | Median time to alarm |
|---|---|---|---|---|
| 3-of-4 vote (application) | 0.533 ± 0.036 | 5.99 ± 3.04 | 0.862 | 0.98 s |
| spatial vote (reference) | 0.493 ± 0.023 | 2.40 ± 0.54 | 0.832 | 1.10 s |
| **CUSUM, matched** | **0.582 ± 0.042** | 6.03 ± 2.96 | 0.877 | **0.83 s** |
| CUSUM, 1/min | 0.335 ± 0.050 | 0.85 ± 0.55 | 0.316 | 2.93 s |

**Paired, CUSUM matched minus the 3-of-4 vote:**

| Metric | Difference | Seeds |
|---|---|---|
| Voted recall | **+0.049 ± 0.027** | higher in 5/5 (+0.042, +0.005, +0.069, +0.072, +0.056) |
| False alarms/min | +0.04 ± 0.96 | 3 higher, 2 lower: no change on average |
| Median time to alarm | **−0.15 ± 0.14 s** | faster in 3/5, slower in 0/5 |
| Segments confirmed | +0.015 ± 0.016 | higher in 3/5, lower in 0/5 |

- **Verdict:** at the same false-alarm rate, the sequential test confirms about 5 points more drone windows (5/5 seeds) and alarms about 0.15 s sooner, with no retraining. It's a strict improvement over the vote on this data.
- **The 1/min setting costs too much:** recall falls by 0.20, and the median alarm takes 2.9 s. The h grid's upper end (40) bound in seeds 3 and 4, so their training rate stayed above 1/min. At 1 false alarm per minute, the limit is the GRU's scores, not the alarm rule.
- **Per-seed h (matched):** 4.05, 4.05, 2.80, 3.65, 2.85. The training false-alarm rates being matched vary a lot by seed (3.3–10.4 per minute), as they do for the vote.
- **Not done:** the Phase 1 finder. There are no out-of-fold training boxes for it to calibrate h on, so the plan limited E18 to the CNN.

## E19: blade-pass frequency as an auxiliary GRU target

**Setup:**
- Both arms fine-tune `time_gru` seed N for 10 epochs on FRED Phase 3 (original resolution).
- `aux` also regresses the Phase 1 FFT's `peak_hz`. It's labelled on 4,988 training drone windows with 150–1000 Hz peaks and prominence ≥ 5.39 (the median), weighted 0.5.
- `control` is identical with weight 0.
- Deviation from Max's proposal: original FRED, not converted `silky-t1`, which isn't on this laptop (stated in the plan).
- An out-of-memory crash on the first launch happened before any number was produced. After the fix, everything ran once.

**Validation, mean ± std over 5 seeds:**

| Metric | control | aux | aux − control (paired) |
|---|---|---|---|
| **AUC (primary)** | 0.9811 ± 0.0018 | 0.9829 ± 0.0013 | **+0.0018 ± 0.0022** (higher 4/5, 1 tie at 0.0000) |
| AUC, events thinned to 15% | 0.858 ± 0.010 | 0.870 ± 0.007 | **+0.012 ± 0.007 (5/5)** |
| Window recall at own threshold | 0.949 | 0.946 | −0.003 (1/5 higher) |
| Window false alarms/min | 17.0 | 15.5 | −1.5 ± 0.5 (5/5 fewer) |
| Thinned: recall / false alarms per min | 0.501 / 5.19 | 0.490 / 4.47 | −0.012 (1/5 higher) / −0.72 (5/5 fewer) |
| CNN pipeline, 1 box, voted recall | 0.581 | 0.567 | −0.014 ± 0.003 (0/5 higher) |
| CNN pipeline, voted false alarms/min | 8.95 | 7.41 | −1.54 ± 1.15 (4/5 fewer) |
| Frequency error (aux head), median | — | 30 Hz | diagnostic only (the control's head is untrained) |

**Verdict:**
- **Ranking improves.** AUC is up slightly on full windows (+0.002, 4/5) and clearly on sparse ones (+0.012, 5/5), the case that matters for our far drone.
- **At the operating point, it trades a little recall for fewer false alarms.** The thresholds rise (+0.45 logit, 5/5), giving about 1–1.5 fewer false alarms per minute and about 1 point less recall.
- **The head learns the rotor.** It predicts blade-pass frequency to a median 30 Hz (about 8% of a typical 390 Hz).
- **Modest, consistent, free:** the labels come from the FFT at no cost.
- **For comparison:** Max's thinned-event fine-tune on converted data gave +0.050 thinned AUC. The two are compatible, so the next test is both together on `silky-t1`, which is Max's lane.

**Weights:** `runs/overnight-2026-12-03/e19/{control,aux}/seed_N.pt` plus `seed_N.json` (they load as `time_gru`); the auxiliary heads are in `head_N.pt`. They're gitignored.

## What this suggests (not decided here)

1. **E18 is the cheapest real gain we have:** +5 points voted recall and faster alarms at the same false-alarm rate, from an alarm-rule change alone. Adopting it in the live demo changes the application's alarm rule, so it's Chris's and Max's call. It can't go into the December 8 numbers without rewriting 6069 sections 1.5 and 2.1.12 from this run.
2. **E19 plus thinning on converted data** is the natural next training run (Max).
3. **Both need unseen data to confirm:** drone-free outdoor recordings and labelled flights from our camera.
