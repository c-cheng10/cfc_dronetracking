# Results: why packet deletion breaks the networks

Run December 28 to 29, 2026, for [RESEARCH_QUESTION.md](RESEARCH_QUESTION.md). Everything is on the Phase 3 validation recordings with 5 seeds. The test split was not opened. Cells are AUC / matched AUC unless stated, and "deleted" means event packets removed at random.

**Read with [RESULTS_fix_2026-12-30.md](RESULTS_fix_2026-12-30.md),** which shows that closing the candidate path doesn't fix the problem.

## Short answer

Longer time gaps cause most of the collapse at 50% deleted. In all three networks nearly all of the loss comes through the step that computes new memory content. The CfC's lead over the GRU at 50% deleted mostly disappears when both use the same learning rate.

## 1. What causes the collapse

Deletion makes gaps longer, lowers the event count and shortens the sequence. Each was changed separately, at 50% deleted.

| Change | GRU | LSTM | CfC with memory |
|---|---:|---:|---:|
| None (complete windows) | 0.979 / 0.972 | 0.979 / 0.961 | 0.979 / 0.953 |
| Count reduced only | 0.979 / 0.972 | 0.979 / 0.961 | 0.979 / 0.953 |
| Packets removed, original gaps kept | 0.946 / 0.914 | 0.952 / 0.913 | 0.955 / 0.919 |
| Longer gaps only, all packets kept | 0.597 / 0.787 | 0.718 / 0.839 | 0.689 / 0.824 |
| All three (real deletion) | 0.549 / 0.774 | 0.693 / 0.834 | 0.682 / 0.829 |

At 90% deleted the gaps explain less. Restoring them brings the GRU from 0.556 to 0.687, so losing most of the packets does much of the damage there.

## 2. Which part of the network

Packets removed at 50%, with longer gaps sent to one input path and original gaps to the others. AUC:

| Network | Path given longer gaps | AUC |
|---|---|---:|
| GRU | candidate state | **0.553** |
| | update gate | 0.945 |
| | reset gate | 0.948 |
| LSTM | cell candidate | **0.679** |
| | input gate | 0.952 |
| | forget gate | 0.950 |
| | output gate | 0.950 |
| CfC with memory | CfC input layer | **0.729** |
| | time gate | 0.949 |
| | LSTM | 0.950 |

The CfC input layer feeds the CfC's two candidate states and also sets its time gate's coefficients, so that path is less specific than the GRU's candidate state.

## 3. The learning rate explains most of the CfC's lead at 50%

The GRU's best rate was 0.01 and the CfC's was 0.003. Trained at 0.003, the GRU scores 0.655 at 50% deleted, not 0.549.

| Deleted | GRU at 0.003 | CfC with memory at 0.003 | Lead | Seeds where the CfC leads |
|---|---:|---:|---:|---:|
| 50% | 0.655 | 0.682 | +0.027 | 3 of 5 |
| 90% | 0.545 | 0.772 | +0.227 | 4 of 5 |

On matched AUC the two are level at 50% (0.831 and 0.829).

## 4. New models

Each at its best rate by matched AUC on complete windows.

| Model | Rate | Complete | 50% deleted | 90% deleted |
|---|---:|---:|---:|---:|
| GRU, gaps fixed at 1 ms | 0.003 | 0.966 / 0.927 | 0.908 / 0.836 | 0.723 / 0.597 |
| LSTM, gaps fixed at 1 ms | 0.003 | 0.965 / 0.917 | 0.907 / 0.817 | 0.761 / 0.603 |
| CfC with memory, gaps fixed at 1 ms | 0.001 | 0.958 / 0.888 | 0.921 / 0.824 | 0.775 / 0.654 |
| Plain CfC, real gaps | 0.001 | 0.966 / 0.902 | 0.678 / 0.758 | 0.534 / 0.489 |

- Real gaps raise the GRU's matched AUC on complete windows by 0.045 (0.972 against 0.927), and leave it with a lower AUC once packets are deleted (0.549 against 0.908).
- The plain CfC collapses too, so its time gate doesn't protect it. Its seeds range from 0.478 to 0.857 at 50% deleted.
- Five of the 16 runs stopped with a non-finite loss: both CfC models at 0.003 and 0.01, and the fixed-gap GRU at 0.01.

## Hypotheses

| | Result |
|---|---|
| H1, gaps are the cause | **Held.** Restoring them recovers 92% of the AUC the GRU lost at 50% deleted |
| H2, the time gate costs less than the LSTM | **Failed.** Each costs under 0.01 AUC (0.949 and 0.950) |
| H3, one GRU path dominates | **Held.** Restoring the candidate state's gaps alone gives 0.947, as much as restoring all three |
| H4, capping gaps helps | **Failed.** With gaps capped at 7.1 ms the GRU scores 0.524, better in 1 of 5 seeds |

## Limits

- Validation has been scored many times, so these results are exploratory until the test split confirms them.
- Restoring original gaps uses information a real detector wouldn't have. It identifies the cause and isn't a fix. Training with deleted packets remains the only fix that has worked (GRU 0.966 at 50% deleted).
- Why longer gaps in the candidate state separate drones from background so badly is still open.
- Deletion is simulated.
