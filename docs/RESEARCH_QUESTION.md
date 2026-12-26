# Science fair research question

Set by Max on December 26, 2026, for Chris to review. Written before any of the tests below were run. The numbers under "What we already know" are earlier validation results.

## The question

**When half of the event packets in a drone-detection window are deleted, a GRU trained on complete windows drops to 0.549 AUC, while a CfC with LSTM memory keeps 0.682. How much of that difference is caused by the longer time gaps that deletion creates, and through which part of each network do those gaps do the damage?**

"Part" means a named input path:

- **GRU:** the update gate, the reset gate or the candidate state.
- **CfC with memory:** the CfC's time gate, the CfC's input layer or the LSTM that carries its memory.

## What we already know

Phase 3 split, validation recordings, 5 seeds, each model at its best learning rate. Each cell is AUC / matched AUC. Matched AUC uses drone and background windows with nearly equal event counts.

| Model, trained on complete windows | 0% deleted | 50% deleted | 90% deleted |
|---|---:|---:|---:|
| GRU | 0.979 / 0.972 | 0.549 / 0.774 | 0.556 / 0.626 |
| LSTM | 0.979 / 0.961 | 0.693 / 0.834 | 0.638 / 0.614 |
| CfC with memory | 0.979 / 0.953 | 0.682 / 0.829 | 0.772 / 0.621 |

1. **The CfC's lead over the GRU at 50% is +0.133 AUC, in 4 of 5 seeds.** The seeds vary a lot: the CfC's run from 0.519 to 0.795.
2. **The LSTM does as well as the CfC at 50%.** It has no continuous-time part, so the CfC's time gate may not be the reason for the lead. The CfC with memory also contains an LSTM.
3. **Event count is not the cause.** On the smaller Phase 1 split, a GRU with no event-count input still fell to 0.783, against 0.822 with it (November 26 entry in FINDINGS.md).
4. **The gaps are the main suspect.** On the Phase 1 split at 50% deleted, a GRU with every gap fixed at 1 ms scored 0.938, and the same GRU with real gaps scored 0.822.
5. **Training with deleted packets removes the difference.** Both models then score about 0.96 at 50% deleted (GRU 0.966, CfC 0.959).

The project does not claim that a CfC is the better detector. On complete windows the GRU leads on matched AUC.

## Hypotheses

- **H1, gaps are the cause.** Restoring the original gaps after deletion recovers at least half of the AUC the GRU lost at 50% deleted.
- **H2, the time gate is not the reason.** Feeding altered gaps only to the CfC's time gate costs less AUC than feeding them only to its LSTM.
- **H3, one GRU path dominates.** Restoring the gaps in a single GRU path recovers more than half of what restoring them in all three recovers.
- **H4, the cause predicts a fix.** Limiting gaps to the range seen in training, with no retraining, raises the GRU's AUC at 50% deleted in at least 4 of 5 seeds.

Any of these can fail, and a failure gets reported.

## Tests on the models we already have

1. **Learning-rate check.** The GRU's best rate was 0.01 and the CfC's was 0.003. Score the GRU and LSTM trained at 0.003 under deletion, in case the faster rate caused the fragility.
2. **Separate the causes.** Three things change when packets are deleted: gaps get longer, the event count falls and the sequence gets shorter. Change each one alone, then in combination.
3. **Separate the paths.** Give altered gaps to one path at a time and correct gaps to the others (H2, H3).
4. **Look inside.** Compare gate values and hidden states on the same windows before and after deletion.
5. **Try the fix** (H4).

## Models to train

All on the Phase 3 split, 5 seeds, 40 epochs, with the existing protocol.

| Model | Why |
|---|---|
| GRU, gaps fixed at 1 ms | Shows what the GRU loses without real timing. Exists only on the Phase 1 split |
| LSTM, gaps fixed at 1 ms | Same control for the LSTM. Not built yet |
| CfC with memory, gaps fixed at 1 ms | Same control for the CfC. Exists only on the Phase 1 split |
| Plain CfC, real gaps | Separates the CfC from the LSTM attached to it. Exists only on the Phase 1 split |

## Running it

`/opt/anaconda3/bin/python scripts/fair_overnight.py` runs the tests, then the training, five processes at a time (about 1.9 GB each). It can be stopped and restarted. Results go to `runs/fair-2026-12-26/`. `src/train/gap_paths.py` describes each test.

- Every new model is trained at learning rates 0.0003, 0.001, 0.003 and 0.01.
- For H4, the limit is the 99th percentile of the gaps in the training windows, 7.1 ms.
- The hypotheses were pushed on December 26 before any test ran. The code was then tried on one seed and every 60th validation window (352 windows). Those numbers were seen, and no hypothesis was changed because of them.

## Rules

- FRED data only. The SilkyEvCam is not part of this question.
- Report the mean, the standard deviation and the per-seed comparison for every result.
- Validation has been scored about 30 times, so results on it are exploratory.
- The test split (FRED's challenging split) stays closed. Max and Chris open it once, together, after the models and the analysis are final.
- Deletion is simulated. The result describes missing packets in FRED recordings, and says nothing yet about a real camera losing events.

## For Chris

Edit this file on the `science-fair` branch if you disagree with the question, a hypothesis or its threshold. Changes need to happen before the tests run.
