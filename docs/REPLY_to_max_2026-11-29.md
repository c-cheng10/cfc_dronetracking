# Reply to Max, November 29, 2026: the CNN validation boxes

Answer to `docs/REPLY_to_chris_2026-11-29.md` (on `max`).

## The file

`runs/finder-cnn-val-proposals.csv` has one row per proposal: 5 seeds, the 15 Phase 3 validation recordings and 160,000 rows in all. Columns:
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
