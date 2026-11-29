"""Per-frame CNN boxes before merge() for the DJI Mini 2 validation recordings (Max's 11-29 follow-up).

python scripts/export_cnn_raw_boxes.py OUT.csv      (demo detector: runs/fred-detector-phase3, seed 0)

One row per peak with probability >= MIN_PROB (the merge input), with merged_rank = the merged proposal
it joined (0 is the demo box). A snapshot with no such peak gets one row with no_predictions = 1.
Checked against runs/finder-cnn-val-proposals.csv (merged boxes, seed 0, rank < 3).
"""
import csv
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
from src import finder_cnn
from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.finder_fusion import DETECTOR

RECORDINGS = ["train/199", "train/203", "train/207"]
SEED = 0

assert set(RECORDINGS) <= set(load_splits("phase3")[1]), "not Phase 3 validation"
finder_cnn._check_merge()
device = "cuda" if torch.cuda.is_available() else "cpu"        # the cache was built on cuda
model = finder_cnn.load_detector(DETECTOR, SEED).to(device)
merged_csv = {}
with open("runs/finder-cnn-val-proposals.csv") as f:
    for r in csv.DictReader(f):
        if r["seed"] == str(SEED) and r["recording"] in RECORDINGS:
            merged_csv[(r["recording"], int(r["window_start_us"]), int(r["rank"]))] = [float(r[k]) for k in ("x1", "y1", "x2", "y2")]

with open(sys.argv[1], "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["recording", "window_start_us", "frame_end_us", "frame", "no_predictions", "prob", "x1", "y1", "x2", "y2", "merged_rank"])
    for name in RECORDINGS:
        ev = finder_cnn.load_events(name)
        raw = []
        proposals = finder_cnn.window_proposals(ev, model, device, raw)
        win_starts = np.arange(0, int(ev[2][-1]) - finder.WIN_US + 1, finder.HOP_US)
        checked = 0
        for w0, (boxes, _), (ends, frame, probs, pk, owner) in zip(win_starts, proposals, raw):
            for k, box in enumerate(boxes[:3]):
                want = merged_csv.get((name, int(w0), k))
                assert want is not None and np.allclose(box, want, atol=0.06), (name, w0, k, box, want)
                checked += 1
            for fi, end in enumerate(ends):
                sel = np.flatnonzero((frame == fi) & (owner >= 0))
                if not len(sel):
                    wr.writerow([name, int(w0), int(end), fi, 1, "", "", "", "", "", ""])
                for i in sel[np.argsort(-probs[sel], kind="stable")]:
                    wr.writerow([name, int(w0), int(end), fi, 0, repr(float(probs[i])), *(repr(float(v)) for v in pk[i]), int(owner[i])])
        assert checked == sum(1 for key in merged_csv if key[0] == name), name
        print(f"{name}: {len(win_starts)} windows, {checked} merged boxes match the CSV", flush=True)
