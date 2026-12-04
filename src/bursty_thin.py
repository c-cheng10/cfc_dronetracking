"""Does thinning FRED's drone events in bursts, rather than at random, make the GRU score them like our far drone?
A diagnostic on training recordings only (validation is not used). Results: docs/LIVE_DEMO_RESULTS_2026-11-30.md.

python -m src.bursty_thin --out runs/eval-silky/bursty_thin.json

Background: thinned at random to 15% (our far drone's events per box pixel), converted FRED drones 10-20 px across
score -0.5 at the median; our far drone scores -6 to -12. Random thinning leaves FRED's events evenly spread in time,
while ours arrive in clumps: in far_boxed_151823's CNN boxes the packet gaps have a coefficient of variation of 3.87
(FRED, recorded: 0.38), the longest gap is 90 ms (2.5) and 87% of 5 ms bins hold an event.

Windows: converted FRED Phase 3 training recordings, drone 10-20 px on our camera, the live CNN's box on the drone
(runs/blade/box_rows_live_train.json), up to N_WINDOWS spread over recordings, fixed seed. Box events only; the live GRU
(time_gru seed 0) scores them as src/live_demo.py does.
Conditions, each keeping 15% of the box's events on average:
- random: every event kept with probability 0.15;
- bursty(on, off): time alternates between on and off stretches with exponential lengths of mean ON_MS and OFF_MS
  (random start); events in on stretches are kept with probability 0.15 x (on + off) / on, none in off stretches.
The burst lengths are chosen by matching INPUTS, not the score: over the grid below, on a first subset of windows,
the (on, off) whose median gap CV, longest gap and busy-bin share sit closest to far_boxed_151823's (log distance on
the first two, absolute on the third, summed). Then every window is scored as recorded, random and at that bursty
setting.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import eval_silky as ev
from src import phase1_find as finder
from src.bench_latency import gru_score
from src.compare_gru_inputs import features

KEEP = 0.15
ON_MS = (10, 20, 40, 80, 160, 320)
OFF_MS = (5, 10, 20, 40, 60, 90)
N_WINDOWS, N_FIT = 600, 200
TARGET = {"gap_cv": 3.868, "max_gap_ms": 89.855, "busy_5ms": 0.87}        # far_boxed_151823, runs/eval-silky/gru_inputs_t1.json
CONVERTED = Path("data/FRED_silky/t1")


def bursty_mask(t, w0, on_ms, off_ms, rng):
    """Keep mask for event times t (us) in [w0, w0 + window): alternating on/off stretches, exponential lengths."""
    q = KEEP * (on_ms + off_ms) / on_ms
    edges, state = [w0 - rng.uniform(0, (on_ms + off_ms) * 1000)], rng.random() < on_ms / (on_ms + off_ms)
    states = []
    while edges[-1] < w0 + finder.WIN_US:
        states.append(state)
        edges.append(edges[-1] + rng.exponential((on_ms if state else off_ms) * 1000))
        state = not state
    k = np.searchsorted(edges, t, side="right") - 1
    on = np.asarray(states)[np.clip(k, 0, len(states) - 1)]
    return on & (rng.random(len(t)) < q)


def window_events(cache, name, w0, box):
    if name not in cache:
        cache.clear()
        cache[name] = ev.load(CONVERTED, name)
    x, y, t, p = cache[name]
    a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
    x, y, t, p = x[a:b], y[a:b], t[a:b], p[a:b]
    i = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
    return x[i], y[i], t[i], p[i]


def measure(pipe, x, y, t, p, box, w0, keep):
    f = features(t[keep], p[keep], x[keep], y[keep], box, w0)
    f["score"] = float(gru_score(pipe.gru, pipe.stats, t[keep], p[keep], x[keep], y[keep], box, w0)) if keep.sum() else None
    return f


def med(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return float(np.median(v)) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    pipe = ev.pipelines()["silky"]
    rows = json.loads(Path("runs/blade/box_rows_live_train.json").read_text())["rows"]
    pick = [r for r in rows if r["classes"] and r["on_drone"] and r["side"] is not None and 10 <= r["side"] < 20]
    pick = [pick[i] for i in sorted(rng.choice(len(pick), min(N_WINDOWS, len(pick)), replace=False))]
    fit_idx = set(rng.choice(len(pick), min(N_FIT, len(pick)), replace=False).tolist())
    print(f"{len(pick)} windows from {len({r['sequence'] for r in pick})} recordings", flush=True)
    cache, windows = {}, []
    for r in sorted(pick, key=lambda r: (r["sequence"], r["w0"])):
        windows.append((r, *window_events(cache, r["sequence"], r["w0"], r["box"])))

    grid = {}
    fit_windows = [w for i, w in enumerate(windows) if i in fit_idx]
    for on in ON_MS:
        for off in OFF_MS:
            if KEEP * (on + off) / on > 1:
                continue
            fs = [features(t[m], p[m], x[m], y[m], r["box"], r["w0"])
                  for r, x, y, t, p in fit_windows for m in [bursty_mask(t, r["w0"], on, off, rng)] if m.sum() > 1]
            g = {k: med(fs, k) for k in TARGET}
            g["distance"] = (abs(np.log(g["gap_cv"] / TARGET["gap_cv"])) + abs(np.log(g["max_gap_ms"] / TARGET["max_gap_ms"]))
                             + abs(g["busy_5ms"] - TARGET["busy_5ms"]))
            grid[f"{on}/{off}"] = g
    best = min(grid, key=lambda k: grid[k]["distance"])
    on, off = map(int, best.split("/"))
    print(f"burst setting matched on inputs: on {on} ms, off {off} ms -> {grid[best]}", flush=True)

    out = {"recorded": [], "random": [], "bursty": []}
    for r, x, y, t, p in windows:
        out["recorded"].append(measure(pipe, x, y, t, p, r["box"], r["w0"], np.ones(len(t), bool)))
        out["random"].append(measure(pipe, x, y, t, p, r["box"], r["w0"], rng.random(len(t)) < KEEP))
        out["bursty"].append(measure(pipe, x, y, t, p, r["box"], r["w0"], bursty_mask(t, r["w0"], on, off, rng)))
    keys = ("events_per_px", "packet_size", "packet_on_std", "gap_cv", "max_gap_ms", "busy_5ms", "score")
    summary = {c: {**{k: med(v, k) for k in keys},
                   "gru_fires": float(np.mean([f["score"] is not None and f["score"] > pipe.threshold for f in v]))}
               for c, v in out.items()}
    report = {"windows": len(windows), "recordings": sorted({w[0]["sequence"] for w in windows}), "keep": KEEP,
              "target_far_boxed_151823": TARGET, "burst_on_ms": on, "burst_off_ms": off, "grid": grid,
              "gru_threshold": pipe.threshold, "summary": summary}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    for c, s in summary.items():
        print(c, {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})


if __name__ == "__main__":
    main()
