# Planned experiment: a GRU per grid cell as the finder

Status: **shelved (2026-11-28).** The CNN finder reached recall 0.881 ± 0.008 at 3 boxes, above the 0.85 cutoff below, so finding is not the bottleneck. The GRU is: at 1 box per window the CNN finder finds 0.80 of drones against Phase 1's 0.66, but CNN + GRU ends at recall 0.626 against 0.606 (paired by seed, +0.021 ± 0.017), with the same false alarms. The GRU rejects most of the extra drones the CNN finds. See `runs/finder-gru-cnn-1box.json` and `runs/finder-gru-cnn.json`.

## Why

Today the system has two stages. A finder proposes up to 3 boxes per 0.5 s window, then the packet GRU decides whether each box is a drone. The GRU only sees timing inside boxes that something else chose. Both finders we have, the Phase 1 count grid and the CNN detector (`src/finder_cnn.py`), choose boxes from event counts or frames, which throws away the sub-millisecond timing that makes the GRU work.

This experiment puts the timing model into the "where" step too. It is a YOLO-style grid in which every cell runs the packet GRU on its own events and predicts "drone centred here" plus a box.

## When to run it

Decide after `python -m src.finder_cnn --detector runs/fred-detector-phase3` reports its recall on the Phase 3 validation recordings (the share of drone windows with a box on the drone, which caps the GRU's recall):

| CNN finder recall at 3 boxes | Decision |
|---|---|
| 0.85 or higher | Don't run it. Finding is solved well enough; work on false alarms and the live demo. |
| Below 0.85, and the misses are mostly small or faint drones (Mini 2, Tello) | Run it. Timing may see drones too small to show up in a frame. |
| Below 0.85, and the misses are spread evenly | Fix the CNN first (more epochs, more frames per window) before building a new model. |

For comparison, the Phase 1 finder reaches 0.662.

## Design (fixed before any result)

- **Grid:** 40-pixel cells over the 1280×720 frame, so 32×18 = 576 cells. Same 0.5 s windows stepped every 0.25 s, and the same hot-pixel mask as `src/phase1_find.py`.
- **Input per cell:** the cell's events in the window, turned into packets by `packets_from_events` exactly as for a box, with x and y relative to the cell. Also the log event count, standardised with Phase 3 training statistics.
- **Model:** the `time_gru` architecture with two heads: one objectness logit, and four box values (centre offset within the cell, log width and height in cell units), as in `src/train/event_detector.py`. All cells in a window share weights and run as one batch.
- **Labels:** from FRED's annotations, using the swept box (the union of the drone's boxes across the window), as in `finder2.run_sequence`. A cell is positive when the swept box's centre falls inside it; the box targets come from that swept box. Every other cell is negative, including cells the drone passes through off-centre. Collisions keep the larger box, as in `encode_boxes`.
- **Loss:** focal loss on objectness plus smooth L1 on boxes, normalised by the number of positive cells (as in `training_loss`).
- **Empty cells:** cells with fewer than `min_count` events (taken from `experiments/phase1_find_params.json`) are scored as "no drone" without running the GRU. This is the main speed saving; it must be logged so it can't hide misses.
- **Output:** per window, keep the top 3 local maxima of objectness (3×3 cell peaks), giving the same `cands` format as `finder2.run_sequence`. Then two scores:
  1. as a finder feeding the existing packet GRU (`src/finder_gru.py`), compared against the CNN finder;
  2. alone, with its objectness as the detection score (one stage).
- **Training and evaluation:** Phase 3 training recordings only. 5 seeds paired by seed with the CNN finder runs, mean ± std. Learning rate 0.01, as for the Phase 3 GRUs. The challenging split stays closed.

## What it is compared on

The same table `src/finder_gru.py` prints: recall at the box level, false detections per camera-minute, and both again after the 3-of-4 vote. It is compared with:
- the Phase 1 finder plus the GRU: 0.606 / 12.93, voted 0.535 / 6.44;
- the CNN finder plus the GRU (pending);
- the cell GRU alone.

## Costs and risks

- **Compute:** about 576 cells, minus the empty ones, every 0.25 s, against 3 boxes today. The GRU has about 4,900 parameters, so this is probably fine on a laptop CPU, but it has not been measured. Measure it before claiming real time.
- **Class imbalance:** about 1 positive per 576 cells. Focal loss handles this for the CNN detector, but the GRU has never been trained this way.
- **Drones on cell borders:** the centre cell sees only part of the drone's events. The box offsets cover location, but the objectness may be weak. If so, the fallback is to feed each cell its 3×3 neighbourhood (120 px) and keep the 40 px output grid.
- **New code:** a cell dataset builder, a training script and a finder adapter, written as new files. No edits to the shared training code or to `experiments/phase3_sequences.json`.

## Not in scope

ConvGRU and ConvLSTM backbones (RED, RVT). They work on frames and lose the same sub-frame timing as the CNN, so they don't test the idea.
