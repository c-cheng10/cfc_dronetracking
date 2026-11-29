"""Export cached CNN validation proposals to CSV for Max, and cross-check top-1 IoU against the swept GT boxes."""
import csv
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
from src import phase1_find as finder
from src.finder_fusion import CACHE
from src.train.cnn import SEEDS

out = sys.argv[1]


def top1_iou(results):
    ious = []
    for res in results:
        c = res["cands"]
        w = c[:, 0].astype(int)
        first = np.r_[True, w[1:] != w[:-1]]               # stored best first within a window
        gt = {}
        for row in res["gt"]:
            gt.setdefault(int(row[0]), []).append(row[3:7])
        for row in c[first]:
            g = gt.get(int(row[0]))
            ious.append(0.0 if not g else float(finder.iou(row[None, 1:5], np.array(g, dtype=float)).max()))
    return np.array(ious)


def report(label, ious):
    n = len(ious)
    print(f"{label}: {n} top proposals, >=0.50 {(ious >= 0.5).sum()} ({(ious >= 0.5).mean():.1%}), "
          f">=0.75 {(ious >= 0.75).sum()} ({(ious >= 0.75).mean():.1%})")


p1 = pickle.loads((CACHE / "val_phase1.pkl").read_bytes())[0]
report("Phase 1 (check vs Max: 1,867/5,289 and 279)", top1_iou(p1))
with open(out, "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["seed", "recording", "window_start_us", "rank", "x1", "y1", "x2", "y2", "detector_prob"])
    for s in SEEDS:
        results = pickle.loads((CACHE / f"val_seed{s}.pkl").read_bytes())[0]
        for res in results:
            c = res["cands"]
            w = c[:, 0].astype(int)
            rank = np.arange(len(w)) - np.searchsorted(w, w)
            for row, r in zip(c, rank):
                wr.writerow([s, res["name"], int(res["win_starts"][int(row[0])]), int(r),
                             *(f"{v:.1f}" for v in row[1:5]), f"{row[5]:.4f}"])
        report(f"CNN seed {s}", top1_iou(results))
