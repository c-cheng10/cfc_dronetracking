"""Replay our camera's clips (experiments/silkyev/clips/*.npz) through the live pipeline with chosen weights.

python -m src.score_clips --out runs/eval-silky/clips_thin.json \\
    --model live --model thin-gru:gru=runs/silky-t1/thin-gru \\
    --model thin-both:gru=runs/silky-t1/thin-gru,detector=runs/silky-t1/thin-detector

Every full 0.5 s window of each 2 s clip goes through Pipeline.window at 640x480 (fred=False), as src/live_demo.py
runs our camera: the CNN's top box, the GRU's score for it and whether it clears that model's threshold. Without a
box there is no score. The clips are from December 1 and none of them was used in training; they are few (2-5 full
windows each), so treat the result as a check that the change moves our camera's windows, not a measurement.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import phase1_find as finder
from src.live_demo import DETECTOR, GRU, Pipeline

CLIPS = Path("experiments/silkyev/clips")
W, H = 640, 480


def parse_model(spec):
    name, _, rest = spec.partition(":")
    dirs = {"gru": GRU, "detector": DETECTOR}
    for item in filter(None, rest.split(",")):
        k, _, v = item.partition("=")
        if k not in dirs:
            raise ValueError(f"unknown key {k} in --model {spec}")
        dirs[k] = Path(v)
    return name, dirs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help="name[:gru=DIR,detector=DIR]")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    report = {}
    for spec in args.model:
        name, dirs = parse_model(spec)
        pipe = Pipeline("cnn", W, H, False, 1, None, dirs["gru"], dirs["detector"])
        report[name] = {"gru": str(dirs["gru"]), "detector": str(dirs["detector"]), "threshold": pipe.threshold, "clips": {}}
        for f in sorted(CLIPS.glob("*.npz")):
            d = np.load(f)
            x, y, t, p = (d["x"].astype(np.int32), d["y"].astype(np.int32), d["t"].astype(np.int64),
                          d["p"].astype(np.float32))
            rows = []
            for w0 in range(0, int(t[-1]) - finder.WIN_US + 2, finder.HOP_US):
                a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
                box, n, score = pipe.window(x[a:b], y[a:b], t[a:b], p[a:b], w0)
                rows.append({"w0": w0, "box": None if box is None else [round(float(v), 1) for v in box], "events": n,
                             "score": score, "alarm": score is not None and score > pipe.threshold})
            report[name]["clips"][f.stem] = rows
            line = " ".join("-" if r["score"] is None else f"{r['score']:+.1f}{'*' if r['alarm'] else ''}" for r in rows)
            print(f"{name:12s} {f.stem:24s} {line}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
