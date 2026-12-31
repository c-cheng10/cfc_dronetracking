# Handoff to Chris: the science fair work, December 26 to 31, 2026

Written by Claude Code for Max. Everything is on the `science-fair` branch, which starts from `optimisation` at b5947c1. Nothing has been merged into `max`, `chris` or `main`.

## The short version

- **Question:** why do our networks lose accuracy when event packets are deleted, and does the CfC really hold up better than the GRU?
- **Answer so far:** they learn to read timing, every training window had a similar range of time gaps, and deleting packets makes the gaps longer than anything they saw. Accuracy then collapses.
- **The CfC's advantage at 50% deleted was mostly a learning-rate difference.** At the same rate it leads by 0.027 AUC, in 3 of 5 seeds.
- **Our redesigned GRU didn't fix it.** Training with deleted packets is still the only fix that works.
- **Next:** repeat the test on heartbeat data. The data is ready, and no plan or model exists yet.
- **LiquidMap** is parked until after the April 3 fair.

## What we need from you

1. **Agree on the research question by January 2.** The current wording is in [RESEARCH_QUESTION.md](RESEARCH_QUESTION.md). The recommendation is to keep it, because it was written before the tests, and to report the failed predictions. The project title should not say that CfCs beat GRUs.
2. **Say yes or no to the heartbeat test** (section 5).
3. **Keep FRED's test split closed** until we both agree on which models and comparisons get scored. We score it once.

## Words used here

- **Packet:** a group of consecutive events. **Gap:** the time from one packet to the next.
- **AUC:** the chance that a random drone window scores above a random background window. 0.5 is guessing.
- **Matched AUC:** the same, on pairs with nearly equal event counts, so counting events doesn't help.
- **Seed:** one training run with its own random start. Every number below is a mean of 5.
- **Candidate state:** the new memory content a GRU drafts at each step. Its **gates** decide how much old memory to keep.

All numbers are on the Phase 3 validation recordings.

## 1. Where the question came from

A GRU trained on complete windows fell to 0.549 AUC with half the packets deleted, and the CfC with memory kept 0.682. We set out to explain that difference, and pushed four hypotheses before running anything.

## 2. What causes the collapse

Full write-up: [RESULTS_fair_2026-12-29.md](RESULTS_fair_2026-12-29.md).

We deleted half the packets but gave the networks the original gap values:

| Network | Real deletion | Original gaps restored |
|---|---:|---:|
| GRU | 0.549 | 0.946 |
| LSTM | 0.693 | 0.952 |
| CfC with memory | 0.682 | 0.955 |

- **The gaps cause most of it at 50% deleted.** The lower event count has no measurable effect. At 90% deleted, restoring the gaps only brings the GRU from 0.556 to 0.687, so losing the packets themselves matters there.
- **In the trained GRU the damage enters through the candidate state.** Longer gaps there alone give 0.553. In either gate alone they give 0.945 or higher.
- **The CfC's time gate isn't what protects it.** A plain CfC, without the attached LSTM, also collapses, to 0.678.

## 3. The learning-rate problem

The GRU had been trained at 0.01 and the CfC at 0.003, each model's best rate on complete windows.

| Deleted | GRU at 0.003 | CfC with memory at 0.003 | Seeds where the CfC leads |
|---|---:|---:|---:|
| 50% | 0.655 | 0.682 | 3 of 5 |
| 90% | 0.545 | 0.772 | 4 of 5 |

On matched AUC they are level at 50% (0.831 and 0.829), and the CfC leads by 0.046 at 90% (0.621 against 0.575). The 90% lead is unexplained.

## 4. The fix we tried

Plan, written before training: [PLAN_fix_2026-12-30.md](PLAN_fix_2026-12-30.md). Results: [RESULTS_fix_2026-12-30.md](RESULTS_fix_2026-12-30.md).

We built a GRU whose gap input reaches its gates and never its candidate state.

| Model at rate 0.003 | Complete | 50% deleted | Range over seeds at 50% |
|---|---:|---:|---:|
| Standard GRU | 0.982 | 0.655 | 0.606 to 0.715 |
| Redesigned GRU | 0.971 | 0.720 | 0.466 to 0.913 |
| Standard GRU, trained with deletions | 0.974 | 0.966 | 0.963 to 0.971 |

The main prediction failed. With one path closed, the network used timing through the others. The candidate state is where the standard GRU happens to use timing, and removing that path doesn't remove the problem. This corrects how the December 29 result should be read.

**Not tested:** that the narrow range of training gaps is the cause. It fits all the results, including why training with deletions works.

## 5. The next test: heartbeats

**Why:** without a second dataset, the finding is only about drones in FRED. Atrial fibrillation (AF) is an irregular heart rhythm that can be spotted from the times between beats. A detector that misses a beat merges two gaps into one, which is what deleting a packet does.

| Dataset | Use | Recordings | Beats | Hours AF / normal |
|---|---|---:|---:|---:|
| [Long-Term AF](https://physionet.org/content/ltafdb/1.0.0/) | training and validation | 84 | 9.0 million | 1,006 / 800 |
| [MIT-BIH AF](https://physionet.org/content/afdb/1.0.0/) | final test, scored once | 25 | 1.2 million | 93 / 149 |

`python -m src.data.heartbeat` downloads the annotation files (about 20 MB), checks them against PhysioNet's checksums and prints this summary. `load(database, record)` returns beat times and rhythm changes.

Suggested design, not agreed yet:

- Write the predictions first, as before.
- Train the GRU, LSTM and CfC with memory, each with and without deleted beats, 5 seeds, all at the same set of learning rates.
- Keep each patient entirely in training or in validation. In Long-Term AF, 30 recordings are only AF and 3 have none, so a model could learn the patient. Also report the 51 recordings that have both rhythms.
- MIT-BIH AF's beats come from an uncorrected automatic detector, so it contains real detection errors.

Weaknesses: a missed beat makes a normal rhythm look irregular, so some failure is expected. Gaps are the only input, so the fixed-gap control can't be repeated.

## 6. How it compares with ISEF winners

We searched ISEF's abstract database. All eight Robotics and Intelligent Machines First Awards we found from 2022 to 2026 built a new method or machine. The closest project to ours, [MERIT (2026, Third Award)](https://abstracts.societyforscience.org/Home/FullAbstract?projectId=28489), found a cause inside a network, proved it by changing it, and then used it to improve accuracy. We have the first two parts. The keyword search may have missed entries.

**Prior work to read before we claim anything is new:** Phased LSTM, T-LSTM and GRU-D (time inside recurrent networks), and [TIDES](https://arxiv.org/pdf/2605.09742), which also tests robustness to dropped data. We have only seen these in search results.

## 7. Running it yourself

You need the Phase 3 data from [HANDOFF_chris.md](HANDOFF_chris.md). Weights and results are in the repo, so nothing has to be retrained to check the numbers.

| Command | What it does |
|---|---|
| `python -m src.train.gap_paths --model gru --out FILE` | the cause and path tests in section 2 (also `lstm`, `mmcfc`) |
| `python -m src.train.rate_shift --runs DIR --split phase3 --out FILE` | deletes packets at 0 to 90% for every model in DIR |
| `python scripts/fair_overnight.py 3` | everything in sections 2 and 3, three jobs at once (13 hours on Max's Mac) |
| `python scripts/fair_fix.py 3` | everything in section 4 (7.5 hours on Max's Mac) |

- **The two `fair_` scripts only work on a Mac,** because `scripts/watchdog.py` uses macOS commands. On Windows, run `src.train.packets` directly with the arms and rates listed in the scripts.
- **Memory:** about 1.9 GB per job once the window caches exist. The first run builds them and peaked at 5.7 GB.
- **`--script` is broken** for these models since the no-count GRU was added (TorchScript rejects the readout). Leave it off.

| Path | What it holds |
|---|---|
| `runs/fair-2026-12-26/` | fixed-gap models, the plain CfC, and the cause and path tests |
| `runs/fair-fix-2026-12-30/` | the redesigned GRU and its opposite |
| `src/models/packet_models.py` | the new arms: `time_lstm_const`, `time_gru_gates`, `time_gru_candidate` |

Five of the 16 runs in the first folder stopped with a non-finite loss and have no results: both CfC models at 0.003 and 0.01, and the fixed-gap GRU at 0.01.

## 8. Still to do for the fair

1. Freeze the question and title.
2. Decide on the heartbeat test, then run it if we agree.
3. Score FRED's test split once.
4. Make the figures, the report and the board.
5. Both of us should be able to explain a GRU, a CfC, AUC and the gap-restoring test without notes.
