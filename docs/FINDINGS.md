# Findings log

A running record of what we have measured, newest first. Add a dated entry for each result, including the ones that go against us, and never edit an old entry to change what it said: if a later result overturns it, add a new entry and mark the old one superseded.

Each entry says what was run, the numbers, and where the files are. AUC is the probability that a random drone window scores higher than a random background window (0.5 = coin flip, 1.0 = perfect).

---

## November 29, 2026 (Chris, overnight): a GRU trained on CNN boxes closes the gap; the tracker doubles the time a drone is boxed

**Run:** `docs/PLAN_overnight_2026-11-29.md`, with settings fixed before scoring. Full results are in `docs/RESULTS_overnight_2026-11-29.md`. Phase 3 validation, 5 seeds, paired. Branch `overnight-2026-11-29`, not yet merged or reviewed.

- **The GRU trained on out-of-fold CNN boxes** (a 2-fold detector, fine-tuned from `time_gru` for 10 epochs) raises AUC on CNN boxes from 0.851 to 0.934 at 3 boxes (+0.083 ± 0.023, 5/5 seeds), and from 0.872 to 0.916 at 1 box. Against the application's pipeline (Phase 1, 1 box, 0.931) it's level on AUC. Per window, recall is 0.647 against 0.606 (5/5 higher) at 9.6 against 12.9 false alarms per minute. After the 3-of-4 vote it's level: 0.548 against 0.535.
- **A spatial vote** (the 3-of-4 support must lie within 64 px per window of lag) on that pipeline gives recall 0.522 at 3.3 false alarms per minute, against the application's 0.535 at 6.4. That's −0.013 ± 0.032 recall and −3.2 ± 2.5 false alarms per minute, lower in 5/5. It was picked from about 14 scored setups, so it's unconfirmed. On Phase 1 boxes the spatial vote cuts voted recall to 0.356: the any-box vote there partly confirms drones with alarms on other objects.
- **Score fusion** (GRU + CNN confidence) raises AUC less than retraining does (0.918 at 3 boxes). Recalibrating the threshold alone only moves the operating point.
- **Miss analysis:** on CNN boxes the original GRU accepts 87–97% of DJI drones, but 49% of Betafpv and 60% of DarwinFPV hits. In Phase 1's larger boxes it accepts those at 87% and 85%.
- **Growing small CNN boxes to 48 px** for the GRU's input doesn't help (AUC −0.004 ± 0.003 at 1 box, 0/5 higher). It adds events, so recall and false alarms both rise. The rejections come from the GRU never having trained on CNN boxes, not from a lack of events.
- **The demo replay by drone type:** the DJI Mini 2 (closest to our Mini 4K) is boxed 51% of the time, the Mini 3 91%, the Tello 64%, the FPV drones 49–50%.
- **The demo replay with CNN boxes and the original GRU** (1 box, nothing retrained): the DJI Mini 2 is boxed **93%** of the time (+0.421 ± 0.018, 5/5), the Tello 86% (+0.225), all drones 64% (+0.043, 5/5). Off-drone box time is 3.3 against 8.3 s per minute. It's worse on FPV drones (−0.11 to −0.22).
- **CfC + memory on real Phase 1 boxes:** AUC 0.910 against the GRU's 0.931. The GRU still leads.
- **The demo loop replayed** (Phase 1, GRU, vote, `src/tracker.py`): the drone is boxed 59.8% of the time with the tracker, against 26.9% from alarm boxes alone (+0.329 ± 0.010, 5/5). Off-drone box time falls from 14.6 to 8.3 s per minute.
- **Latency** on Chris's laptop (AC power, idle): Phase 1 + GRU at 11.5 ms mean and 15.1 ms 95th percentile per window; the CNN path at 33 ms on CPU. All under the 250 ms budget. On battery under load, 3–4× slower.
- The 2-fold detector folds are unequal (validation AP50 0.765 and 0.629), which is a caveat on everything fitted to out-of-fold boxes.

## November 28, 2026 (Chris): CNN finder: it finds more drones, but the GRU rejects most of the extra ones

**Run:** `src/finder_cnn.py` (full-frame detector `runs/fred-detector-phase3`, 8 epochs, Phase 3 training recordings only), scored through `src/finder_gru.py --finder cnn`. Phase 3 validation, 5 seeds, detector seed N paired with GRU seed N.

| Setup | Finder recall | Recall | False/min | 3-of-4: recall / false/min |
|---|---:|---:|---:|---:|
| Phase 1, 1 box (application) | 0.662 | 0.606 | 12.9 | 0.535 / 6.4 |
| Phase 1, 3 boxes | 0.729 | 0.662 | 20.0 | 0.601 / 13.5 |
| CNN, 1 box | 0.799 ± 0.009 | 0.626 | 13.1 | 0.533 / 6.0 |
| CNN, 3 boxes | 0.881 ± 0.008 | 0.714 | 48.9 | 0.648 / 35.4 |

- The GRU's AUC is 0.931 on Phase 1 boxes and 0.872 on CNN boxes. It confirms 92% of Phase 1's hits but 78% of the CNN's. **The GRU, not the finder, is the bottleneck on CNN boxes.**
- At 1 box, the two finders tie end to end (+0.021 ± 0.017 recall).
- Training the detector for 16 epochs instead of 8 gave AP50 0.764 against 0.757 (+0.006 ± 0.011), so 8 wasn't undertrained.
- The GRU-per-cell finder plan (`docs/PLAN_cell_gru_finder.md`) is shelved, since finder recall is above its 0.85 cutoff.

Files: `runs/finder-cnn.json`, `runs/finder-gru-cnn.json`, `runs/finder-gru-cnn-1box.json`, `runs/finder-gru-phase1-3box.json`, `runs/fred-detector-phase3-e16/`.

## November 26, 2026: Phase 3 CfC sweep (Chris's lane, finished on Max's machine): the GRU still leads

**Run:** `time_mmcfc`, plain and drop-trained (0.9), on the Phase 3 split at rates 0.0003, 0.001 and 0.003, 5 seeds, protocol unchanged (Chris ran `--threads 1 --script`). Chris trained seeds 0 to 3 and seed 4 up to epochs 15 to 28 on Windows (torch 2.15.0); **seed 4 of every run was finished on Max's Mac** (torch 2.12.1) from Chris's committed checkpoints, so it isn't bit-identical to what his laptop would have produced. At 0.01 both versions diverged on seed 0 (non-finite loss) and weren't rerun. Results, the packet-drop test and the event test are on the `chris` branch under `runs/phase3-cfc-2026-11-25/`; the GRU lane's event test is `runs/phase3-2026-11-24/lr0.01/event_shift.json`.

Validation matched AUC by rate (AUC at the best rate in the last column):

| Model | 0.0003 | 0.001 | 0.003 | 0.01 | Best AUC / matched AUC |
|---|---:|---:|---:|---:|---:|
| GRU (Max's lane) | 0.751 | 0.951 | 0.969 | **0.972** | 0.979 / 0.972 |
| CfC + memory | 0.658 ± 0.191 | 0.932 | **0.953** | diverged | 0.979 / 0.953 |
| GRU, drop-trained | 0.848 | 0.917 | 0.956 | **0.961** | 0.973 / 0.961 |
| CfC + memory, drop-trained | 0.837 | 0.914 | **0.935** | diverged | 0.962 / 0.935 |

At 0.0003, seed 4 of the plain CfC ended at 0.385 matched AUC, below guessing, after its loss spiked to 2.38.

Robustness, each model at its best rate, AUC / matched AUC, mean of 5 seeds:

| Shift | GRU | CfC + memory | GRU, drop-trained | CfC + memory, drop-trained |
|---|---:|---:|---:|---:|
| None | 0.979 / 0.972 | 0.979 / 0.953 | 0.973 / 0.961 | 0.962 / 0.935 |
| 50% of packets dropped | 0.549 / 0.774 | 0.682 / 0.829 | 0.966 / 0.923 | 0.959 / 0.899 |
| 90% of packets dropped | 0.556 / 0.626 | 0.772 / 0.621 | 0.923 / 0.706 | 0.924 / 0.717 |
| Events thinned to 25% | 0.923 / 0.852 | 0.937 / 0.836 | 0.934 / 0.868 | 0.926 / 0.833 |
| Events thinned to 10% | 0.849 / 0.732 | 0.883 / 0.709 | 0.872 / 0.758 | 0.870 / 0.716 |
| Timestamps jittered 2 ms | 0.959 / 0.914 | 0.957 / 0.889 | 0.953 / 0.908 | 0.924 / 0.864 |

**What it means:**

- **On Phase 3 the GRU beats every CfC variant on matched AUC,** by 0.019 at each model's best rate (0.972 against 0.953), and the CfC can't use the rate that helps the GRU most.
- **Trained the ordinary way, the CfC holds plain AUC better under shifts** (packets dropped: +0.133 at 50%, 4 of 5 seeds, and +0.216 at 90%, 5 of 5; events thinned to 10%: +0.034, 4 of 5), but on matched AUC it is level or behind under every event shift (thinned to 10%: −0.023, 1 of 5 seeds; jitter 2 ms: −0.025, 0 of 5). Its edge is on windows that event count already separates.
- **Drop-trained, the two are level when packets drop** (AUC 0.959 against 0.966 at 50%, 0.924 against 0.923 at 90%), and the GRU leads on matched AUC under every event shift (by 0.026 to 0.043; under events thinned to 25% or 10% and 2 ms jitter, in all 5 seeds).
- Chris's November 24 claim (the CfC degrades less under event thinning and jitter) fails here as it did on the old split.

---

## November 26, 2026: alarm voting, the GRU on finder boxes, a better finder grid, and the count check

All on the Phase 3 split, Max's lane, with the Phase 3 GRU at rate 0.01 unless stated. Rules were fixed before each result. Nothing touched the test split.

**Alarm voting** (`src/track_vote.py`, saved validation scores, no retraining). Windows grouped by recording, FRED track ID and box; a rule "k of n" confirms when k of the last n windows alarmed. Windows are 0.5 s every 0.25 s, so neighbours share half their events; "every other window" uses windows 0.5 s apart. Mean of 5 seeds:

| Rule | Drone-window recall | False alarms per background-box minute | Median s to first confirmation |
|---|---:|---:|---:|
| Single window | 0.923 | 12.9 | 0.00 |
| 2 of 2 | 0.871 | 6.6 | 0.25 |
| 3 of 4 | 0.878 | 6.0 | 0.75 |
| 4 of 4 | 0.785 | 3.5 | 0.75 |
| 2 of 2, every other window | 0.847 | 5.4 | 0.50 |

Voting halves false alarms but doesn't remove them, because they cluster: the same background box keeps firing for seconds. Averaging the 5 seeds' scores raises AUC from 0.979 to 0.985.

**The GRU on the finder's boxes** (`src/finder_gru.py`). The Phase 1 finder, unchanged (one box per 0.5 s window), on the 15 validation recordings: 5,289 proposals, 3,703 on a drone (IoU above 0.1 with the swept drone box). Events in each proposal become packets exactly as for FRED's boxes. Per minute of camera time, not per background box:

| Scorer | Proposal AUC | Drone windows detected | False detections per camera-minute | After 3-of-4 vote |
|---|---:|---:|---:|---:|
| Finder alone (ceiling) | | 0.662 | 57.5 | |
| FFT, frozen threshold | 0.760 | 0.528 | 24.5 | 0.437 / 12.2 |
| GRU | 0.931 | 0.606 | 12.9 | 0.535 / 6.4 |
| GRU, drop-trained | 0.905 | 0.592 | 14.8 | 0.516 / 8.2 |

The GRU's AUC falls from 0.979 on FRED's boxes to 0.931 on the finder's, but it still beats the FFT on both detection and false alarms. The finder is the limit: it puts a box on the drone in 66% of drone windows, and on the two Mini 2 recordings only 32% (train/207) and 41% (train/203). In most of the missed windows it proposes nothing, because a cell needs 16 times the window's mean count and noise or busy backgrounds raise the mean.

**A finder grid on the training recordings** (`src/finder2.py`, `src/finder_tune.py`; validation not touched). Threshold rules: Phase 1's (16 or 8 × the mean cell count), mean plus k standard deviations, and each cell against its own median over the previous 2 s; 1, 3 or 5 boxes per window. `finder2` reproduces the Phase 1 finder exactly at Phase 1's setting. Recall is the share of drone windows with a box on the drone:

| Setting | Recall | False boxes per minute |
|---|---:|---:|
| Phase 1 (16 × mean, 1 box) | 0.509 | 61 |
| Mean + 5 std, 3 boxes | 0.761 | 151 |
| Mean + 3 std, 3 boxes | 0.829 | 224 |
| History, k = 8, 3 boxes | 0.866 | 445 |
| History, k = 8, 5 boxes | 0.884 | 786 |

Train/206 (Mini 2) rises from 0.10 under Phase 1's rule to above 0.55 with mean + 3 std (it isn't among that setting's three worst recordings) and to 0.73 with history, 5 boxes. More boxes mean more for the GRU to reject, so the choice has to be made end to end: **not done yet** (stage B, the GRU on the shortlisted settings, still on training recordings, then validation once). The history rule suppresses a drone that hovers in one cell for more than 2 s.

**Does the event-count input cause the packet-drop collapse?** (`time_gru_nocount`, Phase 1 split, rate 0.001, `runs/count-check-2026-11-26/`). No. Without the count at the readout the GRU matches the original on complete windows (AUC 0.978 against 0.979, matched 0.913 against 0.911) and falls as far when packets drop: AUC 0.783 against 0.822 at 50% dropped, lower in 4 of 5 seeds. The collapse comes from the recurrent part meeting gaps it never saw in training, which drop training fixes. The count input adds almost nothing.

---

## November 25, 2026 (Chris): the GRU on the finder's own boxes, alarm voting, and the GRU reproduces across machines

> **Superseded in part (November 26):** `src/track_vote.py` and `src/finder_gru.py` were replaced by Max's versions (see the November 26 entry above). The numbers in this entry came from Chris's earlier versions, at commit `c1ab416`.

Three checks, all on Phase 3 validation, using Max's GRUs at rate 0.01 (`runs/phase3-2026-11-24/lr0.01/`) unless stated. Each seed uses its own alarm threshold (2% of training background windows pass), and numbers are means of 5 seeds.

### 1. The GRU reproduces on Chris's machine; the CfC didn't

`python -m src.train.packets --arm time_gru --split phase1 --lr 0.001 --threads 1 --parallel 5 --out runs/check-gru`:

| | Matched AUC | AUC |
|---|---:|---:|
| Chris | 0.909 ± 0.010 | 0.9791 |
| Max | 0.911 ± 0.006 | 0.9793 |

The same check for `time_mmcfc` came out at 0.848 ± 0.037 against Max's 0.889 ± 0.015, with one seed that never converged (see `docs/HANDOFF_from_chris.md`). The shared setup reproduces, so the CfC gap comes from its unstable training, not from the data or the code.

### 2. Alarm voting: "k of a box's last n windows" (`src/track_vote.py`)

Windows are grouped into streams (one FRED box followed over time), and an alarm needs k hits among the stream's last n windows (0.25 s apart). This uses FRED's boxes, so there's no finder or tracker yet. Self-check: rescoring Max's weights gives his validation AUC within 0.002 for every seed, and the "1 of 1" row reproduces his 92.3% recall and 12.9 false alarms per box-minute.

Claim fixed before the run: for the drop-trained GRU, "3 of 4" cuts false-alarm windows per background-box minute at least 5-fold, with recall falling by less than 5 points. **It failed:** false-alarm windows fell only 1.6-fold (8.96 to 5.58) while recall fell 3.7 points.

| Drop-trained GRU | Recall | False-alarm windows / box-min | Alarm episodes / box-min | Median first alarm |
|---|---:|---:|---:|---:|
| 1 of 1 | 0.882 | 8.96 | 3.23 | 0.00 s |
| 2 of 3 | 0.883 | 7.26 | 1.23 | 0.25 s |
| 3 of 4 | 0.845 | 5.58 | 0.75 | 0.50 s |
| 4 of 6 | 0.854 | 5.51 | 0.74 | 0.75 s |

The plain GRU follows the same pattern: 12.86 false-alarm windows and 6.27 episodes per box-minute at "1 of 1", against 6.39 and 1.08 at "3 of 4". Every drone stream raises an alarm at least once under every rule.

**What it means:**

- **Voting cuts separate alarm episodes 4 to 6 fold, but not alarm time.** False alarms come in long runs on the same box.
- **The false alarms are concentrated.** For drop-trained seed 0, 50% come from 4 of 48 background streams and 80% from 8. Two recordings give 68% of them: train/18 (DarwinFPV), where 26% of background windows alarm, and train/13 (Betafpv), where 18% do. Every other recording is at 10% or below, and most are under 2%.
- **Mains flicker isn't the cause.** Those boxes are sparse (median 150 to 230 events per window) and show no steady 50/60 Hz peak. What's in them hasn't been looked at yet. Their event frames are the next thing to check.

Output: `runs/phase3-2026-11-24/lr0.01/track_vote.json`.

### 3. The GRU on boxes the finder proposes (`src/finder_gru.py`)

`src/phase1_find.py` with its frozen Phase 1 parameters, except up to 3 boxes per window instead of 1. Each box's events are packetized as in training and scored by the GRU, with the locked FFT score on the same boxes as the comparison. A drone counts when it has at least 12 annotation frames in the window, and a box matches it at IoU above 0.1 with its swept box. There are 6,445 present drone-windows in total.

Claim fixed before the run: the drop-trained GRU detects at least 90% of the drones the finder's boxes find, and gives fewer false alarms per minute than the FFT. **The first half failed narrowly** (0.648 of 0.729 is 89%). The second half held.

| Scorer | Drones found by a box | Detected | False alarms / min of full frame | AUC, matched vs unmatched boxes |
|---|---:|---:|---:|---:|
| GRU | 0.729 | 0.662 | 19.97 | 0.952 |
| GRU, drop-trained | 0.729 | 0.648 | 20.55 | 0.939 |
| FFT (threshold 3.25) | 0.729 | 0.575 | 66.49 | — |

Seed 0 of the plain GRU, by drone type:

| Drone type | Present | Found by a box | Detected |
|---|---:|---:|---:|
| DJI Mini 3 | 923 | 0.984 | 0.947 |
| Betafpv air75 | 1,030 | 0.767 | 0.635 |
| DarwinFPV cineape20 | 1,482 | 0.738 | 0.584 |
| DJI Tello EDU | 865 | 0.661 | 0.610 |
| DJI Mini 2 | 1,145 | 0.528 | 0.480 |

**What it means:**

- **The GRU holds up on loose boxes.** It accepts about 90% of the drones the finder boxes, and separates matched from unmatched boxes at 0.95 AUC, against 0.979 on FRED's boxes. It has never been trained on finder boxes.
- **Against the FFT on the same boxes,** the GRU detects more drones (0.66 against 0.58) with a third of the false alarms.
- **The finder is the bottleneck.** It boxes only 73% of present drones, and only 53% of DJI Mini 2 drone-windows, the closest FRED type to the Mini 4K we deploy against. On train/175 (Tello) it proposed 12 boxes in 260 drone-windows.
- **The full pipeline is far from the per-box numbers.** Finder plus GRU detects 66% of drone-windows with about 20 false alarms per minute of full frame. Voting (section 2) hasn't been combined with it yet.
- **Caveat:** the finder's parameters were tuned on old-split recordings and scored on the old split's validation recordings before (`experiments/phase1_find_results.txt`). Five of the 15 Phase 3 validation recordings are those old validation recordings.

Output: `runs/phase3-2026-11-24/lr0.01/finder_gru.json`.

### Not done

- Voting on finder boxes, which needs a tracker to link boxes across windows.
- Looking at the event frames of the train/18 and train/13 false-alarm boxes.
- `EventDetector` as the finder (its score isn't recorded).
- The plain-CfC or CfC + memory arms in either test.

---

## November 25, 2026: naturally sparse windows don't break the GRU the way dropped packets do

**Run:** `src/sparsity_slice.py`, Phase 3 validation, using the scores the Phase 3 models saved (no model was rerun). Drone windows were sliced by event count and by box width (small boxes are distant drones), with slice edges at quantiles of the 5,370 drone windows. Each slice is compared with all 15,744 background windows (AUC) and with background windows of nearly the same event count from the same recordings (matched AUC). Per seed: `runs/phase3-2026-11-24/sparsity_slice.json`.

AUC / matched AUC, mean of 5 seeds:

| Drone windows | Events per window | Count alone | GRU | GRU, drop-trained | LSTM | CNN |
|---|---:|---:|---:|---:|---:|---:|
| Sparsest 10% | up to 1,681 | 0.555 | 0.938 / 0.964 | 0.913 / 0.949 | 0.929 / 0.948 | 0.859 / 0.876 |
| Sparsest 25% | up to 3,366 | 0.739 | 0.959 / 0.967 | 0.944 / 0.958 | 0.954 / 0.954 | 0.904 / 0.887 |
| Middle 50% | 3,366 to 25,561 | 0.951 | 0.982 / 0.987 | 0.977 / 0.983 | 0.985 / 0.986 | 0.967 / 0.908 |
| Densest 25% | over 25,561 | 0.990 | 0.992 / 0.983 | 0.994 / 0.982 | 0.994 / 0.980 | 0.988 / 0.856 |
| Smallest 10% of boxes | 15 to 30 px wide | 0.748 | 0.959 / 0.970 | 0.945 / 0.955 | 0.957 / 0.958 | 0.902 / 0.876 |

**What it means:**

- **Sparse drones are harder, but not near guessing.** The GRU's AUC falls from 0.992 on the densest quarter to 0.938 on the sparsest tenth, where event count alone scores 0.555. Its matched AUC there (0.964) is as high as on the full set, so it isn't relying on count.
- **Artificially dropped packets are a harsher test than natural sparsity.** With half the packets dropped the GRU fell to 0.549; on the sparsest real windows it scores 0.938. Training included sparse windows like these, but never windows thinned after packets were formed. The camera Max deploys may still be sparser than anything in FRED.
- **Drop training costs a little on naturally sparse windows** (0.913 against 0.938 on the sparsest tenth), so it isn't free.
- The CNN trails most on sparse and small windows, where it loses 0.08 AUC to the GRU.

---

## November 25, 2026: Phase 3 split, Max's lane: GRU best again, and a plain GRU collapses when packets drop

**Run:** GRU, drop-trained GRU, LSTM and CNN on the Phase 3 split (`--split phase3`: 22 training recordings, 40,314 windows; 15 validation recordings, 21,114 windows; 1,904 matched pairs). Each model at learning rates 0.0003, 0.001, 0.003 and 0.01, 5 seeds, 40 epochs, everything else as in `docs/HANDOFF_chris.md`; each keeps its best rate by validation matched AUC. No CfC was trained here; that is Chris's lane. The test split is not scored. Summary: `runs/phase3-2026-11-24/summary.json`.

| Model (validation) | 0.0003 | 0.001 | 0.003 | 0.01 | Best AUC | Best matched AUC |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 0.751 | 0.951 | 0.969 | **0.972** | 0.979 ± 0.003 | 0.972 ± 0.005 |
| GRU, drop-trained | 0.848 | 0.917 | 0.956 | **0.961** | 0.973 ± 0.007 | 0.961 ± 0.006 |
| LSTM | 0.763 | 0.906 | 0.958 | **0.961** | 0.979 ± 0.004 | 0.961 ± 0.007 |
| CNN | 0.830 | 0.867 | **0.881** | 0.858 | 0.957 ± 0.004 | 0.881 ± 0.013 |

The rate columns are matched AUC. Paired by seed at the best rates, matched AUC: GRU over CNN +0.091 (5 of 5 seeds), over LSTM +0.011 (5 of 5), over drop-trained GRU +0.011 (4 of 5).

At its best rate the GRU flags 92.3% of drone windows with 12.9 false alarms per background-box minute. Its weakest validation recordings are train/175 (Tello, AUC 0.844), train/18 (DarwinFPV, 0.898) and train/13 (Betafpv, 0.918). The three Mini 2 recordings score 0.989 to 0.999.

Packet-drop test at 0.01, AUC / matched AUC:

| Packets dropped | 0% | 25% | 50% | 75% | 90% |
|---|---:|---:|---:|---:|---:|
| GRU | 0.979 / 0.972 | 0.711 / 0.854 | 0.549 / 0.774 | 0.532 / 0.728 | 0.556 / 0.626 |
| LSTM | 0.979 / 0.961 | 0.782 / 0.875 | 0.693 / 0.834 | 0.704 / 0.776 | 0.638 / 0.614 |
| GRU, drop-trained | 0.973 / 0.961 | 0.972 / 0.952 | 0.966 / 0.923 | 0.948 / 0.846 | 0.923 / 0.706 |

**What it means:**

- **The ranking from the small split holds** on four times more training data: GRU first, LSTM close, CNN well behind on matched AUC.
- **A GRU trained on complete windows is unusable once packets go missing.** Its AUC falls to 0.549 with half the packets gone, close to guessing, and much further than on the old split (0.788 there). Why it falls this far has not been checked; the event count it sees at the readout also drops, which is one candidate.
- **Drop training fixes it** at a cost of 0.006 AUC and 0.011 matched AUC on complete windows. Any model we deploy on our own camera should be drop-trained, since our sensor will see fewer events than FRED's.
- **This is the case where a CfC could matter.** Chris's lane should run the same packet-drop test on the CfC trained on complete windows.
- The Mini 2 scores are high, but neighbouring Mini 2 recordings sit in both training and validation, so they may be flattered.

---

## November 24, 2026: thinning and jittering events: the CfC is no more robust than an LSTM; the GRU is the fragile one

**Claim tested** (fixed before any result, in `src/train/event_shift.py`): trained the ordinary way, the CfC and mixed-memory CfC lose less AUC and matched AUC than the GRU and LSTM when events are thinned or jittered, and the drop-trained mixed-memory CfC loses less than the drop-trained GRU, since neither was trained on these shifts.

**Why a new test:** the packet-drop test below removes whole packets, which stretches the gaps. A farther drone or a lower-contrast scene removes *events*, and the packetizer then re-groups what is left: a dense window still gets up to 500 packets, just smaller ones. On train/36, keeping 25% of events moved the median packet gap only from 0.95 to 1.02 ms. So here events are changed first, then each window is re-packetized and its event count recomputed.

**Run:** `python -m src.train.event_shift --runs runs/packets-2026-11-22 --out runs/packets-2026-11-22/event_shift.json`. Same 9 trained arms, 5 seeds, validation windows and 663 matched pairs as below; nothing retrained. *Thin K* keeps each event with probability K. *Jitter S* adds Gaussian noise of S ms to each timestamp and re-sorts. Every arm sees the same shifted events. Self-check: the unshifted rebuild reproduces the 0% numbers of `rate_shift.json` for every arm. The training count statistics are read from the Phase 1 CSVs, so only the validation recordings are needed.

AUC / matched AUC, mean of 5 seeds:

| Arm | none | thin 0.5 | thin 0.25 | thin 0.1 | jitter 2 ms |
|---|---:|---:|---:|---:|---:|
| CfC | 0.960 / 0.851 | 0.957 / 0.803 | 0.945 / 0.739 | 0.918 / 0.668 | 0.955 / 0.835 |
| Mixed-memory CfC | 0.967 / 0.889 | 0.964 / 0.844 | 0.943 / 0.779 | 0.900 / 0.698 | 0.964 / 0.874 |
| LSTM | 0.968 / 0.879 | 0.964 / 0.825 | 0.948 / 0.754 | 0.911 / 0.675 | 0.965 / 0.865 |
| GRU | 0.979 / 0.911 | 0.970 / 0.862 | 0.936 / 0.791 | 0.860 / 0.721 | 0.976 / 0.895 |
| GRU, drop-augmented | 0.967 / 0.897 | 0.959 / 0.847 | 0.942 / 0.787 | 0.891 / 0.755 | 0.965 / 0.880 |
| Mixed-memory CfC, drop-augmented | 0.965 / 0.884 | 0.960 / 0.843 | 0.944 / 0.796 | 0.897 / 0.756 | 0.964 / 0.871 |

Constant-gap arms and the 0.1 and 0.5 ms jitter levels are in the JSON. Jitter up to 0.5 ms changes no arm by more than 0.008.

**What it means:**

- **The claim fails.** On matched AUC every arm trained the ordinary way loses about the same under thinning (0.18 to 0.20 at 10% kept), and the GRU stays ahead of both CfCs at every level. Under 2 ms jitter the CfC and GRU lose the same 0.016. The drop-trained pair are level (0.756 against 0.755 matched at 10% kept).
- **On plain AUC the GRU is the outlier, not the CfC the winner.** At 10% kept the CfC loses 0.042 and the GRU 0.120, so the CfC ends ahead (0.918 against 0.860, 5 of 5 seeds). But the LSTM loses only 0.057 (0.911), level with the CfC. The gain is on windows that event count separates, the same pattern as the packet-drop test: the GRU's use of the event count breaks when counts fall, and its rotor-timing signal does not degrade faster than the others'.
- **Plain AUC is what sets false alarms in deployment,** so "a CfC or an LSTM degrades more gracefully than a GRU when the event rate falls" is a defensible, useful statement. "A CfC generalizes better" is not.
- **Fewer events costs every model a lot of rotor signal.** At 10% of the events matched AUC falls to 0.67 to 0.76 for all arms. This is the first range-like failure curve we have, for PRC-2.
- Every validation recording has now been used for 12 arms and two shift tests. It is a reused set, not a clean held-out one.

**Files:** `src/train/event_shift.py`, `src/data/event_packets.py` (`build_sequence(shifts=...)`), `runs/packets-2026-11-22/event_shift.json` (not committed: `runs/` is git-ignored).

## November 24, 2026: at 0.01 the GRU improves again and both plain CfCs fail

**Run:** the six models whose best rate was 0.003 were retrained at 0.01, same protocol and selection rule as the entry below. Mixed-memory CfC was not run, since it already diverged at 0.003.

| Model (validation) | Matched AUC at 0.003 | Matched AUC at 0.01 | Best rate | Best AUC | Best matched AUC |
|---|---:|---:|---:|---:|---:|
| GRU | 0.951 | **0.971** | 0.01 | 0.990 ± 0.003 | 0.971 ± 0.004 |
| GRU, drop-trained | 0.942 | **0.956** | 0.01 | 0.983 ± 0.004 | 0.956 ± 0.006 |
| LSTM | 0.911 | **0.952** | 0.01 | 0.984 ± 0.006 | 0.952 ± 0.027 |
| CfC + memory, drop-trained | 0.908 | **0.943** | 0.01 | 0.975 ± 0.004 | 0.943 ± 0.007 |
| CfC + memory | diverged | not run | 0.001 | 0.967 ± 0.008 | 0.889 ± 0.015 |
| CNN | 0.882 | **0.887** | 0.01 | 0.962 ± 0.005 | 0.887 ± 0.013 |
| CfC | **0.872** | diverged | 0.003 | 0.970 ± 0.009 | 0.872 ± 0.032 |

Paired by seed at each model's best rate, matched AUC: GRU over CfC + memory +0.082 (5 of 5 seeds), over CfC +0.099 (5 of 5), over LSTM +0.019 (5 of 5), over CNN +0.084 (5 of 5). Drop-trained GRU over drop-trained CfC + memory +0.014 (5 of 5). CfC + memory against the CNN +0.002 (3 of 5).

**What it means:**

- **Both CfCs trained on complete windows hit a stability limit the other models don't.** Each diverged one rate above its best, so their best is bounded, while the GRU, LSTM and CNN were still improving at 0.01.
- **Drop training kept the mixed-memory CfC stable at 0.01,** and it reached 0.943 matched AUC there. The unaugmented version's divergence at 0.003 was one seed (seed 2), so a warm-up schedule or tighter gradient clipping might let it train faster. That has not been tried; it would have to go to every model.
- **The GRU is still at the top of the range** and might improve further above 0.01. That can only widen its lead, so the comparison with the CfC doesn't depend on it.
- **The conclusion is firmer after tuning:** on these validation windows a GRU beats every CfC variant in every seed, and the CfC + memory is level with the CNN.

---

## November 24, 2026: learning-rate sweep widens the GRU's lead

**Run:** every model retrained at learning rates 0.0003 and 0.003, beside the existing 0.001, with 5 seeds, 40 epochs and everything else unchanged. Rates and the selection rule were fixed before any result: each model keeps the rate with the best mean validation matched AUC. Because validation now picks the rate, the numbers below are slightly optimistic, and the challenging split is the only clean test left. Summary: `runs/lr-sweep-2026-11-24/summary.json`.

| Model (validation) | 0.0003 | 0.001 | 0.003 | Best AUC | Best matched AUC |
|---|---:|---:|---:|---:|---:|
| GRU | 0.878 | 0.911 | **0.951** | 0.987 ± 0.002 | 0.951 ± 0.004 |
| GRU, drop-trained | 0.858 | 0.897 | **0.942** | 0.974 ± 0.010 | 0.942 ± 0.006 |
| LSTM | 0.801 | 0.879 | **0.911** | 0.982 ± 0.004 | 0.911 ± 0.023 |
| CfC + memory, drop-trained | 0.821 | 0.884 | **0.908** | 0.969 ± 0.019 | 0.908 ± 0.011 |
| CfC + memory | 0.839 | **0.889** | diverged | 0.967 ± 0.008 | 0.889 ± 0.015 |
| CNN | 0.761 | 0.853 | **0.882** | 0.968 ± 0.003 | 0.882 ± 0.021 |
| CfC | 0.807 | 0.851 | **0.872** | 0.970 ± 0.009 | 0.872 ± 0.032 |

The first three columns are matched AUC. "Diverged" means training loss became non-finite on seed 2, so that rate failed for that model and was not rerun.

Paired by seed at each model's best rate, matched AUC: GRU over CfC + memory +0.062 (5 of 5 seeds), over plain CfC +0.078 (5 of 5), over the CNN +0.069 (5 of 5); CfC + memory against the CNN +0.007 (2 of 5); drop-trained GRU over drop-trained CfC + memory +0.035 (5 of 5).

Packet-drop test at the best rates, AUC at 0 / 50 / 90% dropped: GRU 0.987 / 0.788 / 0.767; CfC 0.970 / 0.920 / 0.866; CfC + memory 0.967 / 0.855 / 0.835; drop-trained GRU 0.974 / 0.972 / 0.939; drop-trained CfC + memory 0.969 / 0.968 / 0.939. Matched AUC at 50%: GRU 0.876, CfC 0.797, drop-trained GRU 0.922, drop-trained CfC + memory 0.890. Per seed: `runs/lr-sweep-2026-11-24/lr0.003/rate_shift.json`.

**What it means:**

- **Tuning helped the GRU most.** Its matched AUC rose from 0.911 to 0.951 and its lead over CfC + memory grew from 0.022 to 0.062. The old shared rate was holding the GRU back more than the CfC.
- **CfC + memory cannot use the faster rate.** It diverged at 0.003 and is the only model whose best rate was 0.001.
- **The sweep is not finished.** Six of seven models did best at 0.003, the highest rate tried, so 0.01 may be better still. Until it is tried, the ranking at the top could still change.
- **The packet-drop pattern holds.** Trained on complete windows, both CfCs lose less AUC than the GRU (90%: 0.866 and 0.835 against 0.767), but the GRU keeps more matched AUC at 50%. Drop-trained, the two are level on AUC (0.939 each) and the GRU leads on matched AUC.

---

## November 23, 2026: dropping packets: the CfC degrades less than a plain GRU, not less than an augmented one

**Claim tested** (fixed before any result): trained at normal event rates, the CfC loses less accuracy than the GRU when validation packets are dropped, even against a GRU trained with packets dropped.

**Run:** `src/train/rate_shift.py`. Validation packets were removed at random at 0, 25, 50, 75 and 90%; a surviving packet's gap becomes the time since the previous survivor, and the event count is recomputed (`src/data/packet_drop.py`). Every arm sees the same dropped packets. Two new arms were trained with `--drop-augment 0.9` (each window loses packets at a rate drawn from 0 to 90%, freshly each epoch): `time_gru_aug` and `time_mmcfc_aug`. Everything else matches the entries below. At 90% the median drone gap is 6.86 ms, too coarse to sample a 200 Hz rotor, so that rate tests how each model degrades, not rotor detection.

AUC, mean of 5 seeds:

| Arm | 0% | 25% | 50% | 75% | 90% |
|---|---:|---:|---:|---:|---:|
| GRU | 0.979 | 0.919 | 0.822 | 0.811 | 0.747 |
| CfC | 0.960 | 0.927 | 0.872 | 0.860 | 0.804 |
| Mixed-memory CfC | 0.967 | 0.928 | 0.855 | 0.863 | 0.835 |
| LSTM | 0.968 | 0.942 | 0.891 | 0.877 | 0.740 |
| GRU, constant gap | 0.969 | 0.956 | 0.938 | 0.915 | 0.890 |
| CfC, constant gap | 0.945 | 0.939 | 0.932 | 0.920 | 0.899 |
| Mixed-memory CfC, constant gap | 0.964 | 0.957 | 0.945 | 0.924 | 0.890 |
| GRU, drop-augmented | 0.967 | 0.964 | 0.957 | 0.945 | 0.922 |
| Mixed-memory CfC, drop-augmented | 0.965 | 0.963 | 0.959 | 0.947 | 0.929 |

Matched AUC, same order: GRU 0.911 / 0.864 / 0.861 / 0.822 / 0.537; CfC 0.851 / 0.829 / 0.799 / 0.707 / 0.547; mixed-memory CfC 0.889 / 0.865 / 0.836 / 0.788 / 0.550; LSTM 0.879 / 0.848 / 0.831 / 0.760 / 0.468; augmented GRU 0.897 / 0.889 / 0.877 / 0.851 / 0.774; augmented mixed-memory CfC 0.884 / 0.882 / 0.869 / 0.826 / 0.751. Every number per seed is in `runs/packets-2026-11-22/rate_shift.json`.

**What it means:**

- **The claim fails as stated.** Against the drop-augmented GRU, the drop-augmented CfC is level (AUC 0.929 against 0.922 at 90%, matched AUC 0.751 against 0.774, the GRU ahead in 5 of 5 seeds), and the unaugmented CfC is far below it (AUC −0.101 at 50%, 0 of 5 seeds).
- **Against an unaugmented GRU, the CfC holds AUC better.** Mixed-memory CfC loses 0.100 less AUC than the GRU at 90% (5 of 5 seeds), 0.046 less at 50% (5 of 5). On matched AUC the difference is small and mixed: 0.036 less loss at 90% (4 of 5 seeds), none at 50% or 75%. So most of the CfC's advantage is in windows that event count already separates, not in the hard pairs.
- **Real gaps make every model fragile when gaps change.** Each constant-gap arm degrades less than its real-gap version, e.g. GRU 0.890 against 0.747 at 90%. A model that learned the training gap distribution fails when it shifts; the CfC's gate softens that but does not remove it.
- **Training with dropped packets fixes it for both models,** at a cost of 0.012 AUC for the GRU at 0% (0.979 to 0.967).
- AUC for the unaugmented CfCs rises from 50% to 75% (0.855 to 0.863). The cause has not been checked.

**For the pitch:** the CfC's timing assumption is a real but small advantage that data augmentation matches. The defensible statement is that a CfC degrades more gracefully than a GRU trained the ordinary way. It is not better than a GRU trained with dropped packets.

---

## November 22, 2026: a memory path lifts the CfC to the LSTM, still below the GRU

**Run:** `src/train/packets.py` with three new time-only arms, same packets, protocol and 663 matched pairs as the entry below. `time_mmcfc` is a mixed-memory CfC: an LSTM cell carries a memory and its state enters the CfC at every packet (hidden 20, backbone 27). `time_lstm` is a plain LSTM (hidden 33), added so a gain cannot be credited to the CfC when it comes from the LSTM. Parameters: 4,823 and 4,952. The challenging split is not scored.

| Arm (validation) | AUC | Matched AUC | Recall | False alarms/min |
|---|---:|---:|---:|---:|
| GRU, real gap (from below) | 0.979 ± 0.001 | 0.911 ± 0.006 | 0.910 | 10.2 |
| Mixed-memory CfC, real gap | 0.967 ± 0.008 | 0.889 ± 0.015 | 0.826 | 7.9 |
| LSTM, real gap | 0.968 ± 0.011 | 0.879 ± 0.023 | 0.860 | 9.4 |
| CfC, real gap (from below) | 0.960 ± 0.011 | 0.851 ± 0.006 | 0.825 | 8.8 |
| Mixed-memory CfC, constant gap | 0.964 ± 0.011 | 0.834 ± 0.032 | 0.844 | 8.6 |

Differences, matched AUC, paired by seed: mixed-memory CfC over plain CfC +0.037 (5 of 5 seeds); over its constant-gap version +0.054 (5 of 5); over the LSTM +0.010 (2 of 5); against the GRU −0.022 (0 of 5).

**What it means:**

- **The memory path helps the CfC,** by 0.037 matched AUC in every seed, and timing still matters inside it.
- **It does not separate the CfC from an LSTM.** The mixed-memory CfC and the LSTM are level (0.889 against 0.879, 2 of 5 seeds in the CfC's favour), so this run cannot credit the gain to the CfC part.
- **The GRU still leads** every CfC variant, by 0.022 matched AUC and 0.012 AUC in all 5 seeds, and has the lowest seed spread.
- **Training is steadier but not steady.** The mixed-memory CfC's loss peaked at 0.80 after epoch 5 (plain CfC: 1.39). Its constant-gap version peaked at 1.57. The learning rate has still not been varied for any arm.
- Cost: 12.5 s per epoch on the Mac CPU, against about 8 s for the plain CfC.

**Files:** `runs/packets-2026-11-22/time_mmcfc*/` and `time_lstm/` (not committed).

---

## November 22, 2026: event packets help the CfC, but the GRU still leads

**Run:** `src/train/packets.py`, seven arms, 40 epochs, 5 seeds, settings fixed before any result. Packets hold N consecutive events and their real gap; only the arms marked "space" also see position and spread. Every window is verified against its stored event count. Same validation windows and 663 matched pairs as the entry below. The challenging split is not scored.

| Arm (validation) | AUC | Matched AUC | Recall | False alarms/min |
|---|---:|---:|---:|---:|
| GRU, real gap | 0.979 ± 0.001 | 0.911 ± 0.006 | 0.910 | 10.2 |
| GRU, constant gap | 0.969 ± 0.018 | 0.815 ± 0.123 | 0.874 | 11.3 |
| CfC, real gap (gate and feature) | 0.960 ± 0.011 | 0.851 ± 0.006 | 0.825 | 8.8 |
| CfC, real gap (gate only) | 0.957 ± 0.020 | 0.815 ± 0.033 | 0.830 | 8.4 |
| CfC, constant gap | 0.945 ± 0.002 | 0.786 ± 0.061 | 0.809 | 8.9 |
| GRU, position and spread added | 0.996 ± 0.003 | 0.992 ± 0.001 | 0.985 | 7.7 |
| CfC, position and spread added | 0.996 ± 0.001 | 0.989 ± 0.003 | 0.991 | 11.2 |

For comparison on the same validation windows: CNN 0.967 ± 0.003 / 0.853 ± 0.018, FFT + count 0.952 / 0.608, count-window CfC 0.953 ± 0.008 / 0.756 ± 0.009.

**What it means:**

- **The GRU beats the CfC on identical packets:** by 0.020 AUC (all 5 seeds) and 0.060 matched AUC (all 5 seeds). The CfC's 0.851 matched AUC is level with the CNN's 0.853, not above it.
- **Timing helps the CfC.** Real gaps beat constant gaps by 0.015 AUC (4 of 5 seeds) and 0.066 matched AUC (5 of 5). Giving the gap only to the gate is 0.036 worse than also giving it as a feature (4 of 5 seeds).
- **Timing helps the GRU too:** 0.096 matched AUC (5 of 5 seeds) with a large spread, because one constant-gap seed reached only 0.596.
- **The CfC trains less steadily.** Its loss spiked up to 1.39 after epoch 5, against 0.75 for the GRU, and the last epoch is kept without selection. A lower learning rate or a decay schedule has not been tried; it would have to go to every arm.
- **Read the space arms as untrusted.** A linear model on the average position and spread, with no timing, scores 0.918 AUC and 0.861 matched AUC on validation. Drone boxes sit on the annotated drone and background boxes sit on scenery, so part of that signal comes from how the boxes were placed. Nothing here separates that from real shape.

**Not done:** the challenging split, YOLO, an `ncps` check, and any change to the CfC cell.

**Files:** `runs/packets-2026-11-22/` (weights and results per arm, force-added to the `max` branch; logs and raw scores are not).

---

## November 22, 2026: first CfC loses to the GRU and the CNN

**Run:** `src/train/recurrent.py` trained a CfC and a GRU, each with the real gap between non-empty 0.5 ms bins and with the gap fixed at 1. Windows, training recordings and validation recordings are the CNN's. Every model has 4,833 to 4,879 parameters and 5 seeds. The recurrent models use AdamW at 0.001, batch 128, gradient norm clipped at 1 and the last epoch. The 12-epoch run was fixed before any result was seen. The 40-epoch run was added after validation showed training loss still falling, so it is secondary; the CNN was retrained at 40 epochs too.

"Matched AUC" compares 663 drone windows with 663 background windows from the same recordings, paired so log event counts differ by under 0.15 (`src/count_matched.py`). Event count alone scores 0.502 on it. 356 of the 663 pairs come from train/95 (Betafpv air75), so this number leans on one recording.

| Model (validation) | AUC, 12 epochs | Matched, 12 | AUC, 40 epochs | Matched, 40 |
|---|---:|---:|---:|---:|
| Event count | 0.932 | 0.502 | | |
| FFT + count | 0.952 | 0.608 | | |
| Inverted variance / mean of bin counts | 0.284 | 0.786 | | |
| CNN | 0.957 ± 0.002 | 0.735 ± 0.019 | 0.967 ± 0.003 | 0.853 ± 0.018 |
| CfC, real gap | 0.942 ± 0.005 | 0.680 ± 0.015 | 0.953 ± 0.008 | 0.756 ± 0.009 |
| CfC, constant gap | 0.939 ± 0.001 | 0.644 ± 0.014 | 0.944 ± 0.003 | 0.703 ± 0.015 |
| GRU, real gap | 0.954 ± 0.007 | 0.767 ± 0.039 | 0.971 ± 0.014 | 0.867 ± 0.089 |
| GRU, constant gap | 0.953 ± 0.003 | 0.765 ± 0.011 | 0.964 ± 0.001 | 0.864 ± 0.016 |

At 40 epochs GRU seed 0 with the real gap had a training loss spike (1.195 near epoch 16) and ended at 0.708 matched AUC; the other four seeds scored 0.904 to 0.909. Seed 0 is kept in the mean, which is why the standard deviation is 0.089.

**What it means:**

- **The CfC target is missed.** At 40 epochs its AUC (0.953 ± 0.008) is level with the frozen FFT + count baseline (0.952) and below the CNN and both GRUs.
- **The real gap helps the CfC,** by 0.036 matched AUC at 12 epochs and 0.053 at 40. For the GRU the difference is 0.002 and 0.003, with the 40-epoch figure inside the seed spread.
- **Shuffling the bins lowers the 40-epoch CNN's matched AUC** from 0.853 to 0.786, the same as variance/mean. At 12 epochs shuffling changed nothing (0.735 to 0.730). Shuffled windows are unlike anything in training, so this does not separate bin order from unfamiliar input.
- **The setup was not equal.** The CfC received raw gaps of 1 to 1,000 and the GRU received log gaps. The CfC cell also has no path that copies its state forward, which the GRU has. Neither explanation has been tested.

**Not done:** the challenging split has not been scored for the CNN, CfC or GRU, and stays closed until the models stop changing. YOLO11n is untrained (`ultralytics` is not installed). The CfC cell follows the published equation and has not been checked against `ncps`.

**Files:** `runs/recurrent-2026-11-22/`, `runs/recurrent-40ep-2026-11-22/` and `runs/cnn-40ep-2026-11-22/` (git-ignored); `heldout.json` in the first two has every model, seed and recording.

---

## November 9, 2026 · Plain FFT trails event count across 58 challenging recordings

Phase 1 tested whether a sharp repeating frequency inside a labelled drone box could distinguish drone windows from background windows. It also established a baseline for later models. The experiment produced precision and recall measurements on FRED, which was the Phase 1 completion criterion in the [README](../README.md#plan-timeline-set-2026-11-01).

The run evaluated the 49 remaining clips from the [FRED challenging split](https://github.com/miccunifi/FRED/blob/main/dataset_splits/challenging/challenging_test_split.txt) with [`src/phase1_fft.py`](../src/phase1_fft.py). It pooled them with the nine previous test clips and kept `train/36` separate because it was used for development. The FFT peak score threshold stayed at 5.2981 and the event count threshold at 4,578. The comparison covers the plain FFT and count scores on preselected boxes. The flicker filter, combined classifier and box finder were outside the scope of this run.

| Clips, busy backgrounds | Score | Precision | Recall | AUC | False alarms per background-box minute |
|---|---|---:|---:|---:|---:|
| 49 new | Plain FFT | 38.5% | 17.9% | 0.632 | 23.69 |
| 49 new | Event count | 50.3% | 51.2% | 0.789 | 42.04 |
| 58 pooled | Plain FFT | 32.9% | 15.9% | 0.615 | 26.97 |
| 58 pooled | Event count | 52.8% | 48.9% | 0.789 | 36.37 |

The pooled results cover 21,929 drone windows and 63,264 busy background windows. Event count ranked drone windows better across thresholds and caught more of them at the frozen threshold. It also produced more false alarms per minute at that threshold, so the recall comparison is at different false-alarm rates. Plain FFT reached 0.810 AUC against shifted boxes, mostly empty sky, compared with 0.615 against busy backgrounds.

See the [full report](../experiments/phase1_challenging_expansion/report.md), [run manifest](../experiments/phase1_challenging_expansion/manifest.json) and [progress log](../experiments/phase1_challenging_expansion/progress.log).

---

## November 6, 2026: steady-peak rejection cuts flicker; combined baseline frozen for the CfC

**Run:** `src/phase1_multiseq.py`, same sets, locked settings and 2% false-alarm rule as the entry below. Both additions were tuned on the tune sequences only.

**Steady-peak rejection (no mains frequency hardcoded).** For each window, look at the same box's other windows 0.5–4 s away (closer ones share samples). Stability is the fraction whose peak is within 2 Hz (one FFT bin) of this window's peak. If stability > 0.40, the window's FFT score is set to 0. The rule never looks at the frequency itself, so it works for 50 Hz or 60 Hz grids. FFT threshold re-tuned to 4.64.

- Active-box false alarms on a 50 or 60 Hz mains harmonic (counted only for this report) fell from 1977 to 214. test/111: 791 → 41; train/108: 578 → 0.
- Real drone windows rejected: 0.1% heldout, 0.2% challenging, worst DarwinFPV on challenging at 0.6%. No steady-hover problem showed up.
- Challenging Mini 3, the case the flicker broke, went from AUC 0.296 to 0.803 against active backgrounds.
- Caveat: the tune sequences contain almost no lights, so tuning measured the rule's cost, not its benefit. The 0.40 cut and the 4 s span are not validated against flicker.

**Combined baseline (the number the CfC has to beat).** Logistic regression in NumPy, fit on tune windows, on standardised log event count, log prominence, stability and log box area (the variant with the best leave-one-tune-sequence-out recall). Weights: log count +3.08, log prominence +1.27, stability +0.20, log area −0.61, bias −2.81; decision log-odds > 1.86. All weights, means and standard deviations are in `experiments/phase1_threshold.json`. The stability weight came out positive because the tune set has no flicker to learn from.

**AUC / recall / false alarms per minute, all types:**

| Set, background | FFT | FFT + stability | Count | Combined |
|---|---|---|---|---|
| Heldout, active | 0.886 / 0.537 / 7.3 | 0.891 / 0.595 / 7.7 | 0.932 / 0.637 / 10.3 | **0.952** / 0.652 / 8.7 |
| Heldout, shifted | 0.965 / 0.537 / 0.95 | 0.965 / 0.595 / 0.84 | 0.992 / 0.637 / 0.34 | **0.996** / 0.652 / 0.08 |
| Challenging, active | 0.527 / 0.059 / 44.0 | 0.706 / 0.072 / 5.0 | **0.797** / 0.374 / 6.9 | 0.775 / 0.226 / 10.2 |
| Challenging, shifted | 0.795 / 0.059 / 2.9 | 0.799 / 0.072 / 1.9 | 0.966 / 0.374 / 0.32 | **0.979** / 0.226 / 0.05 |

**What it means:**

- **The CfC's target:** heldout active AUC 0.952, challenging active AUC 0.775 (and count-only's 0.797 there, since the combined model loses to it). The CfC has to beat both on the same windows; the CSVs carry every score per window (`score_lr_stab_area` is the combined model).
- **The rotor frequency still doesn't beat event count on its own.** FFT + stability beats count only for Betafpv on heldout (0.765 vs 0.705) and Mini 3 on challenging (0.803 vs 0.738).
- **The combined model doesn't reject flicker.** It still has 187 mains-harmonic false alarms on train/35, because it never saw lights in training. Adding a sequence with lights to the tune set is the obvious fix, but it has to come from outside the challenging split.

**Files:** `experiments/phase1_multiseq_results.txt` (per type, precision and false-alarm columns), `experiments/phase1_threshold.json`, CSV columns `stability`, `score_fft_stab`, `score_lr_basic`, `score_lr_stab`, `score_lr_stab_area`. The `_ds2`/`_ds4` CSVs were not regenerated.

---

## November 6, 2026: finding the drone without FRED's boxes

**Run:** `src/phase1_find.py` (plain NumPy). Per 0.5 s window (0.25 s step):

1. Ignore hot pixels (pixels firing in ≥ 90% of the recording's 1 s blocks). This uses the whole recording, an offline shortcut; a live system would need a calibration clip.
2. Count events in 48 × 48 px cells. A cell is dense if its count is ≥ 16 × the window's mean cell count and ≥ 10.
3. Merge touching dense cells into clusters and keep only the largest one (K = 1). Its box stays fixed for the window.
4. Score that box with the locked FFT (prominence, 0.5 ms bins, 50–1000 Hz) and pass it if prominence > 3.25.

Cell size, the density factor, K and the threshold were picked together on the tune sequences to maximise F1 (tune F1 0.691), then frozen in `experiments/phase1_find_params.json`. A candidate finds the drone if its IoU (overlap area ÷ combined area) with the drone's box swept over the window is above 0.1.

**Results** (candidate recall = largest cluster lands on the drone; detection recall = it also passes the FFT; false candidates per minute before → after the FFT; precision of FFT-passing candidates):

| Set | Candidate recall | Detection recall | False / min | Precision |
|---|---|---|---|---|
| Heldout, all types | 0.765 | 0.696 | 53.4 → 21.2 | 0.882 |
| Challenging, all types | 0.428 | 0.237 | 71.3 → 22.9 | 0.689 |
| Development (train/36) | 0.516 | 0.396 | 49.8 → 11.1 | 0.923 |

Heldout per type (detection recall / false per min after FFT): Tello 0.955 / 8.2, Mini 3 0.843 / 18.3, Mini 2 0.761 / 1.6, DarwinFPV 0.621 / 20.7, Betafpv air75 0.219 / 57.4. Challenging: DarwinFPV 0.295, Mini 3 0.282, Betafpv 0.249, Tello 0.067.

Runtime: 0.038 s of compute per second of data overall, 0.134 s/s on the busiest sequence (train/199, 119 M events), file loading excluded. Fast enough for live use on a laptop; untested on a Raspberry Pi 5.

**What it means:**

- **Event density does most of the finding; the FFT adds little.** The frozen threshold of 3.25 sits just above the prominence of pure noise (about 3.0). The DarwinFPV passes at that level even though it has no rotor peak. Raising the threshold to 4 drops challenging detection recall to 0.092.
- **False candidates are other moving things.** Streaks that look like insects or birds and tree clutter pass with peaks around 100–200 Hz.
- **Noisy scenes break the density rule.** In test/178 and train/177 the Tello is plainly visible, but uniform sensor noise raises the window mean, so "16 × mean" misses it. A threshold of mean + k × standard deviation, or background subtraction per cell over time, might fix this. Not tried, to keep the challenging set untuned.
- **Clutter beats small drones.** With one candidate per window, the Betafpv air75 loses to clutter (150–180 false candidates per minute before the FFT).
- **One candidate per window can't report two drones.** K = 1 won only because every tune sequence has one drone, so it caps recall on train/35 and train/36.
- False counts are inflated where annotations have gaps, because a candidate on an unannotated drone counts as false.

**Next (decided November 6):** the box-free finder is the top priority for the live demo. Mains rejection must not hardcode 50 Hz harmonics: Canada's grid is 60 Hz (120/240/360 Hz flicker) and the Mini 2 sits near 300 Hz. Instead, reject peaks whose frequency stays fixed over time. Add a combined FFT + count baseline; that is the number the CfC has to beat.

**Files:** `experiments/phase1_find_results.txt` (per-sequence tables and runtime), `experiments/phase1_find_tune_log.txt`, `experiments/phase1_find_frames_*.png` (candidate boxes against ground truth; the test_178 one comes from a one-off diagnostic run), `experiments/phase1_find_prominence_*.png`.

---

## November 6, 2026: FFT loses to plain event counting on busy backgrounds

**Run:** `src/phase1_multiseq.py` over 20 FRED sequences, all five drone types. Settings locked at 0.5 ms bins, 50–1000 Hz, 0.5 s windows, 0.25 s step. Sets are in `experiments/phase1_sequences.json`:

- tune: train/91, 67, 96, 225, 218 (one per drone type, none in the challenging split)
- heldout: train/92, 58, 95, 224, 199
- challenging: test/111, train/108, test/21, train/78, test/178, train/177, train/99, train/100, train/35 (FRED has no single-drone Mini 2 sequence in the challenging split)
- development: train/36, reported separately because the detector was designed on it

Thresholds were frozen on the tune set as the lowest value with at most 2% false alarms on active background windows: FFT prominence > 5.30, event count > 4578 (`experiments/phase1_threshold.json`).

Two kinds of negatives:

- **shifted:** the drone's box moved to an empty part of the image, mostly sky.
- **active:** same-size boxes in the busiest 25% of the image (trees, buildings, lights), picked from event density every 5 s, preferring boxes whose event counts are closest to the drone's.

The count-only baseline scores a window by the number of events in the box and ignores timing.

**AUC, active backgrounds:**

| Set | FFT | Count only |
|---|---|---|
| Heldout, all types | 0.886 | 0.932 |
| Challenging, all types | 0.527 | 0.797 |
| Development (train/36), all types | 0.592 | 0.894 |

Per type, heldout (FFT / count): Betafpv 0.764 / 0.705, Mini 2 0.981 / 0.982, Mini 3 0.948 / 0.978, Tello 0.963 / 0.987, DarwinFPV 0.750 / 0.969. Challenging: Betafpv 0.684 / 0.777, Mini 3 0.296 / 0.738, Tello 0.501 / 0.955, DarwinFPV 0.668 / 0.794.

False alarms per minute of one background box at the frozen threshold, active, all types: heldout FFT 7.3 vs count 10.3; challenging FFT 44.0 vs count 6.9.

**What it means:**

- The teammate's bar (FFT must beat count-only on harder backgrounds) is **not met**. On this data, the event count alone detects drones better than the rotor frequency.
- **Light flicker** causes most FFT false alarms. Active-box peaks land at exactly 100, 200 and 300 Hz, consistent with lights on 50 Hz mains (FRED comes from the University of Florence, and Italy's grid runs at 50 Hz; the recording sites are not confirmed). In test/111, 705 of 1098 active windows peak at 200 Hz. The Mini 3's blade-pass frequency (200–230 Hz) sits next to the 200 Hz line, which is why the Mini 3 scores 0.296 there.
- **The count matching mostly failed.** In 18 of 22 drone tracks, the busiest background boxes had under half the drone's median event count (ratio 0.02–0.46). Where the ratio reached 0.46–0.62, the FFT beat count by a small margin (0.764 vs 0.705, 0.720 vs 0.703, 0.671 vs 0.658). So the count baseline's win partly reflects that nothing else in these scenes is as busy as a nearby drone.
- **Tello has no rotor signal** on the challenging sequences: FFT AUC 0.520 even against empty sky.
- **Box width:** FFT recall at the frozen threshold rises steadily with width: 0.07 (<20 px), 0.17 (20–30), 0.19 (30–45), 0.31 (45–70), 0.39 (70–100), 0.43 (100–150), 0.56 (>150). There is no sharp cutoff. Drone type matters more: Mini 2 reaches 0.64 at 20–30 px, Betafpv stays at 0.02–0.09 at every width.
- **The 2× and 4× downsampling test was a no-op** (all changes ≤ 0.005). Dividing coordinates only moves box edges; the score sums every event in the box, so the counts don't change. Simulating a smaller sensor needs a model of how each pixel generates events.

**Next:** reject light flicker (superseded: no fixed 100 Hz rule, see the finder entry above); find negatives as busy as the drone (birds, close moving objects) before trusting the count baseline.

**Files:** `experiments/phase1_multiseq_results.txt`, `experiments/phase1_width_bins.png`, `experiments/phase1_downsample.png`, per-window CSVs in `experiments/csv/`.

---

## November 6, 2026: seq 36 is in FRED's challenging test split

Every result below this entry was tuned on train/36, and train/36 appears in `dataset_splits/challenging/challenging_test_split.txt` in the FRED repo. From here on it is reported only as development data and never counted as challenging.

---

## November 6, 2026: DarwinFPV never hovers in seq 36; Mini 3 tone survives motion

**Run:** windows split by box-centre speed (0.1 ms bins).

- Mini 3: AUC 0.926 in fast windows vs 0.882 in slow ones (50–1000 Hz). Motion does not hide its rotor tone.
- DarwinFPV: only 3 of 361 windows move slower than one box-width per second, too few to test a hover. Its slowest third still shows no tone and few events (about 1,200 per window vs 6,200 for the slow Mini 3).

Superseded in part by the multi-sequence entry above (empty-sky negatives only).

---

## November 6, 2026: DarwinFPV event frames look like body motion

Event-frame crops (`experiments/phase1_d_frame_crops.png`): the Mini 3 shows speckle at four arm tips; the DarwinFPV shows one solid blob with opposite-polarity leading and trailing edges, the pattern a moving body makes. Each frame sums about 33 ms, so this is suggestive, not proof.

---

## November 6, 2026: DarwinFPV tone is not hiding above 1 kHz

**Run:** 0.1 ms bins, 50–5000 Hz. The DarwinFPV still shows no stable peak (8% of windows within ±10% of the median peak). Its old 558 Hz median is what pure noise gives in a 50–1000 Hz band, not an alias. The Mini 3 result is unchanged (AUC 0.911 at 50–1000 Hz).

---

## November 6, 2026: first FFT run, seq 36

**Run:** `src/phase1_fft.py` on train/36, 0.5 ms bins, 50–1000 Hz, negatives = empty-sky shifted boxes.

- DJI Mini 3: peak 228 Hz (IQR 206–264), second peak near 450 Hz. Precision 0.93 / recall 0.67 at threshold 4, AUC 0.91.
- DarwinFPV cineape20: no stable peak. AUC 0.78.

Superseded: tuned and tested on the same sequence, against empty sky only, and seq 36 is in the challenging split. See the multi-sequence entry.
