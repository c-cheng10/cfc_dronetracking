"""Could a threshold set on our own background catch our drone? src/eval_ours.py's rows, per model set: the GRU threshold
that gives FA_PER_MIN alarms per minute on run 2's background (set there, never on run 3), then on run 3's drone windows
the share where the CNN's box is on the drone and the GRU clears it, plus the AUC of drone boxes against run 2's
background boxes (how well the scores separate at all, any threshold).

python -m src.eval_ours_threshold runs/ours/live.json runs/ours/thin.json ...
python -m src.eval_ours_threshold runs/ours/thin.json runs/ours/thin_dec5.json     # rows files of one model set merge

Drone windows are scored per recording: run 3 (December 4) and run 4 (December 5), each against run 2's threshold.
Run 4's own background (before takeoff and between its flights) is reported as a check on that threshold.
"""

import json
import sys

import numpy as np

from src import phase1_find as finder
from src.eval_ours import RUN2, RUN3, RUN4, on_drone
from src.phase1_fft import auc

FA_PER_MIN = (0.25, 1.0, 4.0)


def main(paths):
    merged = {}
    for path in paths:
        d = json.loads(open(path).read())
        merged.setdefault(d["models"], []).extend(d["rows"])
    out = {}
    for models, rs in merged.items():
        bg = [r for r in rs if r["rec"] == RUN2 and r["cat"] == "background"]
        minutes = len(bg) * finder.HOP_US / 60e6
        bg_scores = np.sort([r["gru"] for r in bg if r["gru"] is not None])[::-1]
        res = {"background_minutes": round(minutes, 2), "background_boxes": len(bg_scores),
               "background_p50_p99": [round(float(np.percentile(bg_scores, q)), 2) for q in (50, 99)]}
        thr = {fa: float(bg_scores[int(fa * minutes)]) if int(fa * minutes) < len(bg_scores) else float(bg_scores[-1])
               for fa in FA_PER_MIN}
        for rec in (RUN3, RUN4):
            drone = [r for r in rs if r["rec"] == rec and r["cat"] == "drone"]
            if not drone:
                continue
            on = [r for r in drone if on_drone(r["box"], r["label_box"]) and r["gru"] is not None]
            sub = {"drone_windows": len(drone), "boxed_on_drone": len(on),
                   "auc_drone_boxes_vs_background_boxes": round(auc([r["gru"] for r in on], bg_scores), 3) if on else None,
                   "median_drone": round(float(np.median([r["gru"] for r in on])), 2) if on else None}
            own_bg = [r for r in rs if r["rec"] == rec and r["cat"] == "background"]
            own_min = len(own_bg) * finder.HOP_US / 60e6
            for fa in FA_PER_MIN:
                caught = sum(r["gru"] > thr[fa] for r in on)
                sub[f"at {fa}/min"] = {"threshold": round(thr[fa], 2), "drone_windows_caught": caught,
                                       "share_of_drone_windows": round(caught / len(drone), 3),
                                       "alarms_per_min_own_background": round(sum(r["gru"] is not None and r["gru"] > thr[fa]
                                                                                  for r in own_bg) / own_min, 2) if own_min else None}
            res[rec] = sub
        out[models] = res
        print(models, json.dumps(res))
    return out

if __name__ == "__main__":
    main(sys.argv[1:])
