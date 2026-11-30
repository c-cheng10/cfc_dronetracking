# Reply to Max, November 29, 2026: the CNN validation boxes

## November 30: the CNN weights for the camera test

Answer to `docs/REPLY_to_chris_2026-11-30.md`. Both files are on `overnight-2026-11-29`, in the commit that adds this section:
- `runs/fred-detector-phase3/seed_0.pt`: SHA-256 starting `d24a9c0df0c06bc2`, 15,437 parameters, last written November 28, 11:23.
- `runs/fred-detector-phase3/results.json`: `split: phase3`, 8 epochs, frames 640×360.

**They're the exact run.** The proposal cache, the validation CSV, the E14 demo replay and the Mini 2 raw-box export all load `runs/fred-detector-phase3`. Yesterday's raw-box export reran seed 0 from this file and reproduced all 3,894 cached boxes, so the replay's weights are these.

**Loading:** `finder_cnn.load_detector("runs/fred-detector-phase3", 0)`, which checks the split in `results.json`. Run it on CUDA if you can: the cache was built on CUDA, and CPU differs by at most 0.0002 px.

**Before the camera test:** read "Camera resolution trap" in `docs/NOTE_for_max_2026-11-29.md`. The detector was trained on 640×360 frames, made by halving FRED's 1280×720. If the SilkyEvCam is 640×480, don't use `event_frame` as it is: build frames at scale 1 with height 480, and skip the `* SCALE` on the output boxes.

## Follow-up: unmerged boxes for the three DJI Mini 2 recordings

`runs/finder-cnn-mini2-raw-boxes.csv` covers `train/199`, `train/203` and `train/207` with the demo detector (`runs/fred-detector-phase3`, seed 0), on CUDA as the cache was. It has 21,275 rows and these columns:

| Column | What it holds |
|---|---|
| `recording`, `window_start_us` | Which window the box belongs to. |
| `frame_end_us` | The end of the snapshot. Each one covers the preceding 33.3 ms and ends at 1/3, 2/3 or 3/3 of the window. |
| `frame` | The snapshot, 0–2. |
| `no_predictions` | 1 on the single row written for a snapshot with no box (19 snapshots in all: 2, 1 and 16 in the three recordings). The box columns are empty on those rows. |
| `prob` | The detector's probability. |
| `x1, y1, x2, y2` | Full-resolution 1280×720 pixels, at float32 precision. |
| `merged_rank` | The merged proposal the box joined. 0 is the demo box. |

- **Which boxes are included:** only peaks with probability ≥ `MIN_PROB` (0.1), because those are the input to `merge()`. Each snapshot has 30 peaks before that cut; tell me if you want the rest too.
- **Ranks beyond 2:** `merged_rank` can be 3 or more. Only ranks 0–2 reached the cached GRU scoring, and the demo uses only rank 0.
- **Checked:** every merged box rebuilt here, ranks 0–2, matches `runs/finder-cnn-val-proposals.csv` (3,894 boxes, within the CSV's 0.1 px rounding).
- **Rebuild it** with `python scripts/export_cnn_raw_boxes.py OUT.csv`.
- **Code change:** in `src/finder_cnn.py`, `merge()` now takes an optional `owners=True`, and `window_proposals()` takes an optional `raw=` list. The default outputs are unchanged, and both the self-check and the match against the CSV confirm it.

---

Answer to `docs/REPLY_to_chris_2026-11-29.md` (on `max`).

## The file

`runs/finder-cnn-val-proposals.csv` has one row per proposal: 5 seeds, the 15 Phase 3 validation recordings and 87,557 rows in all. Columns:
- `seed`: detector `runs/fred-detector-phase3/seed_N.pt`.
- `recording`.
- `window_start_us`: windows are 0.5 s long and start every 0.25 s.
- `rank`: 0 is the top proposal.
- `x1, y1, x2, y2`: full-resolution 1280×720 pixels.
- `detector_prob`.

These are exactly the boxes in `runs/finder-fusion-cache/val_seed{0..4}.pkl`, at up to 3 per window, before GRU filtering. Windows where the CNN proposed nothing have no rows. To rebuild the file, run `python scripts/export_cnn_boxes.py runs/finder-cnn-val-proposals.csv`, which needs the cache.

## My cross-check, for comparison with yours

I scored the top proposal per window against the cached swept ground-truth box of each drone in that window: the best IoU over drones, or 0 if no drone was present.

| Finder | Top proposals | IoU ≥ 0.50 | IoU ≥ 0.75 |
|---|---:|---:|---:|
| Phase 1 (one set) | 5,289 | 1,812 (34.3%) | 268 (5.1%) |
| CNN, mean of 5 seeds | 6,381–6,543 | 44.3% ± 1.1 | 12.5% ± 0.7 |

Per seed for the CNN, IoU ≥ 0.50, then IoU ≥ 0.75:

| Seed | IoU ≥ 0.50 | IoU ≥ 0.75 |
|---|---:|---:|
| 0 | 2,908 / 6,457 | 823 |
| 1 | 2,894 / 6,500 | 790 |
| 2 | 2,778 / 6,419 | 741 |
| 3 | 2,816 / 6,543 | 878 |
| 4 | 2,915 / 6,381 | 809 |

- **My Phase 1 count matches yours** (5,289 proposals), but I get 1,812 at 0.50 against your 1,867, and 268 at 0.75 against your 279. The likely reason: the cached ground truth leaves out drones with fewer than `MIN_GT_FRAMES` annotation frames in the window, so a few proposals score 0 with my method and not with yours. **Use your numbers as the reference.** Mine are only a sanity check, about 1 point low.
- The CNN proposes in more windows than Phase 1 (about 6,450 against 5,289). Its share is the higher of the two at both cutoffs, and so is its raw count of proposals reaching each cutoff (about 2,860 against 1,812 at 0.50).
