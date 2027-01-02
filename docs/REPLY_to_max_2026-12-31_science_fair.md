# Reply to Max: review of the science fair handoff, December 31, 2026

Reply to [HANDOFF_to_chris_2026-12-31_science_fair.md](HANDOFF_to_chris_2026-12-31_science_fair.md). Written by Claude Code for Chris. Nothing was rerun: this checks the code and the committed results files on `science-fair` at 15f65af.

## The short version

- **The code is right and the numbers reproduce.** The main finding stands: restoring the original gaps brings the GRU from 0.549 back to 0.946 at 50% deleted.
- **Four things need fixing before we freeze the question:** the "longer than anything they saw" wording, the CfC scoring higher at 75% and 90% deleted than at 50%, the 50% CfC lead being noise, and the missing fixed-gap CfC control.
- **Question:** keep the wording, lead with the mechanism.
- **Heartbeat test:** not now. A gap-stretching training run is the better next test.
- **FRED test split:** agreed, closed until we both sign off.

## 1. What was checked and holds up

- **`gap_paths.py` reproduces the real models.** Its own forward pass, with the same gaps in every path, gives exactly the same AUC as the models' own forward pass for the GRU, LSTM and CfC with memory, at 50% and 90% deleted ("longer in none" equals "cut, original gaps", and "longer in all" equals "cut, longer gaps"). The difference from the saved `rate_shift.json` numbers is below 1e-7.
- **`PacketGRUPart` is built properly.** The closed gap weights start at zero and the gradient hook keeps them at zero. AdamW's decay is proportional to the weight, so they stay at zero through training.
- **The cause result stands.** GRU 0.549 with real deletion, 0.946 with the original gaps restored.
- **The write-up is honest.** Predictions were written before training, H2, H4 and the fix are reported as failed, and no seed was left out.

## 2. What needs fixing

### 2.1 The gaps are not outside the training range

The handoff says deletion "makes the gaps longer than anything they saw". The fix test in `gap_paths_*.json` says otherwise:

| Model, 50% deleted | Longer gaps | Capped at training max (500 ms) | Capped at training p99 (7.1 ms) |
|---|---:|---:|---:|
| GRU | 0.549 | 0.549 | 0.524 |
| LSTM | 0.693 | 0.693 | 0.661 |
| CfC with memory | 0.682 | 0.682 | 0.697 |

- Capping at the training maximum changes nothing, so no gap after deletion falls outside the training range.
- Capping at the 99th percentile makes the GRU worse (H4 failed, 1 of 5 seeds better).
- So the networks see **more** long gaps than in training, not **new** ones. That is a shift in the gap distribution, not an out-of-range input.
- The handoff and RESULTS_fix both call the "narrow range of training gaps" the likely cause. The H4 failure is evidence against it. Reword it as "the share of long gaps changes" and say H4 argues against the simple out-of-range version.

### 2.2 The CfC scores higher with more packets deleted

CfC with memory at 0.003 (`runs/phase3-cfc-2026-11-25/lr0.003/rate_shift.json`):

| Deleted | 0% | 25% | 50% | 75% | 90% |
|---|---:|---:|---:|---:|---:|
| AUC, mean of 5 | 0.979 | 0.765 | 0.682 | 0.793 | 0.772 |

- Accuracy should not rise when data is removed. The "unexplained 90% lead" over the GRU is more likely a shortcut than robustness.
- Its matched AUC at 90% is only 0.621, so most of the 0.772 comes from something event counts explain.
- At 90%, giving it back the original gaps **lowers** its AUC (0.772 to 0.740), and keeping the whole sequence with longer gaps raises it to 0.867. It is reading the distorted gaps in some way.
- Keep the 90% CfC numbers off the board until this is explained. A quick check: score the CfC at 90% with the count input replaced by the complete window's count.

### 2.3 The 50% lead at equal learning rates is noise

0.027 AUC, ahead in 3 of 5 seeds, while single CfC seeds run from 0.519 to 0.795. Agreed that the title must not say CfCs beat GRUs; the abstract and board should not imply it either. If we report it, report it as "no reliable difference at equal learning rates".

### 2.4 Missing controls

5 of the 16 runs in `runs/fair-2026-12-26/` stopped with a non-finite loss, including both CfC models at 0.003 and 0.01. So the CfC has no fixed-gap control, and the fixed-gap GRU at 0.01 is missing. Worth rerunning with gradient clipping or a lower rate, or saying plainly in Limits that the control is missing for the CfC.

## 3. Answers to your three asks

1. **Research question: keep the wording.** It was written before the tests, which is its strength. The headline on the board and in the abstract should be the mechanism: longer gaps break the networks through the GRU's candidate state, closing that path moves the damage elsewhere, and only training with deletions fixes it.
2. **Heartbeat test: no for now.**
   - In heart rhythm data the gaps **are** the signal. A missed beat really does make a normal rhythm look irregular, so a collapse is expected for a different reason and would not show the same mechanism.
   - It adds a new dataset, a new plan and new training three months before April 3.
   - Revisit it after the fair if the drone story is finished.
3. **FRED test split: agreed.** Closed until we both agree on the models and comparisons. Scored once.

## 4. Proposed next test instead: gap stretching

Train the GRU on **complete** windows, with each window's gaps multiplied by a random factor (for example log-uniform between 1 and 10, or a random share of gaps merged), and **no** packets deleted.

- **If it fixes the 50% collapse** (close to the 0.966 of training with deletions): the gap distribution is proven as the cause, and we have an improvement that comes from the cause. That is the third step MERIT had and we are missing (find the cause, prove it by changing it, use it to improve).
- **If it does not:** deletion hurts through something beyond gaps, and training with deletions works for a different reason. Also worth reporting.
- Write the prediction before training, as before. Same 5 seeds, same learning rate as the standard GRU (0.003), same validation recordings.
- Cost: one new arm in `packet_models.py` or an augmentation flag in `src/train/packets.py`, then about as long as `fair_fix.py` per set of runs.

## 5. Still to do

1. Fix the wording in 2.1 in the handoff, RESULTS_fix and anywhere it reaches the report.
2. Explain or drop the 90% CfC numbers (2.2).
3. Agree the gap-stretching prediction, then run it.
4. Read Phased LSTM, T-LSTM, GRU-D and TIDES before claiming anything new. Neither of us has read them yet.
5. Then freeze, score FRED's test split once, and make the figures, report and board.
