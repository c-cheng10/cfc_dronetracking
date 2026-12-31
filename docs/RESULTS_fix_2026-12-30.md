# Results: keeping gaps out of the candidate state doesn't fix the GRU

Run December 30, 2026. Predictions are in [PLAN_fix_2026-12-30.md](PLAN_fix_2026-12-30.md), committed before training. Phase 3 validation, 5 seeds, test split not opened. Cells are AUC / matched AUC.

## Short answer

The redesign isn't a reliable fix. A GRU trained without gaps in its candidate state learns to use them through its gates, and still loses much of its accuracy when packets are deleted. Training with deleted packets remains the only fix that works.

## Trained on complete windows

| Model | Rate | Complete | 50% deleted | 90% deleted |
|---|---:|---:|---:|---:|
| Standard GRU | 0.003 | 0.982 / 0.969 | 0.655 / 0.831 | 0.545 / 0.575 |
| Gates only | 0.003 | 0.971 / 0.961 | 0.720 / 0.794 | 0.626 / 0.566 |
| Candidate only | 0.003 | 0.975 / 0.933 | 0.644 / 0.788 | 0.547 / 0.560 |
| Standard GRU | 0.01 | 0.979 / 0.972 | 0.549 / 0.774 | 0.556 / 0.626 |
| Gates only | 0.01 | 0.962 / 0.922 | 0.706 / 0.781 | 0.705 / 0.604 |
| Candidate only | 0.01 | 0.976 / 0.959 | 0.606 / 0.797 | 0.560 / 0.618 |

Gates only at 0.003 ranges from 0.466 to 0.913 across seeds at 50% deleted. At 0.01, one of its seeds scored 0.749 matched AUC even on complete windows. No seed was left out.

At 0.0003 and 0.001 the gates-only GRU scored 0.769 and 0.892 matched AUC on complete windows, and 0.883 and 0.817 AUC at 50% deleted. The standard GRU scored 0.888 and 0.627 there.

## Trained with deleted packets

| Model | Rate | Complete | 50% deleted | 90% deleted |
|---|---:|---:|---:|---:|
| Standard GRU | 0.01 | 0.973 / 0.961 | 0.966 / 0.923 | 0.923 / 0.706 |
| Gates only | 0.01 | 0.972 / 0.961 | 0.965 / 0.925 | 0.922 / 0.714 |

The redesign adds nothing once the training data contains deleted packets.

## Predictions

| Prediction | Result |
|---|---|
| Gates only beats the standard GRU by 0.10 AUC or more at 50% deleted, in 5 of 5 seeds, at both rates | **Failed.** Mean gain +0.065 at 0.003 (ahead in 4 of 5 seeds) and +0.157 at 0.01 (ahead in 5 of 5, but one by only 0.018). On matched AUC the gains are −0.037 and +0.007 |
| It costs at most 0.01 matched AUC on complete windows | **Failed narrowly** at each model's best rate (0.961 against 0.972). At the same rate, 0.003, the cost is 0.008 |
| Candidate only scores 0.70 or less at 50% deleted | **Held** (0.644 and 0.606) |

## What this changes

The December 29 result said the damage enters through the candidate state. That is true of the standard GRU after training. This run shows the candidate state isn't a weak part that can be removed: with that path closed, the network relies on timing through another path and still fails. The likely cause is that every training window had gaps from the same narrow range. That explanation fits the success of training with deleted packets, but it hasn't been tested on its own.
