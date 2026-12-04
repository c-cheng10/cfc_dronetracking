"""Do runs of one polarity make the GRU score FRED's drones like our far drone? A diagnostic on training recordings
only, after src/bursty_thin.py. Results: docs/LIVE_DEMO_RESULTS_2026-11-30.md.

python -m src.polarity_runs --out runs/eval-silky/polarity_runs.json

In our far clip's CNN boxes, a packet of 3-4 events is close to all ON or all OFF (packet ON share spread 0.43;
independent polarities at an ON share of 0.46 would give about 0.25). In converted FRED thinned to 15% it's 0.28-0.30.
Earlier, redrawing our clip's polarities at random moved its GRU score from -6.0 to -2.25, the largest single change.

Same 600 windows and random generator as bursty_thin (converted FRED training, 10-20 px drones, live CNN box on the
drone, live GRU). Each window is thinned to 15% at random and in bursts (on 160 ms / off 90 ms, matched there). Then its
kept events' polarities, in time order, are replaced by alternating runs of ON and OFF: run lengths geometric, mean
L x share / 0.5 for ON runs and L x (1 - share) / 0.5 for OFF runs, so the window keeps its own ON share. L = 1 forces
strict alternation (spread near 0), L = 2 is close to independent polarities, larger L gives longer runs. L is chosen from the grid by matching the median packet ON share spread to our clip's
0.43 on the first 200 windows (inputs, not the score); then every window is scored with and without runs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import eval_silky as ev
from src import bursty_thin as bt
from src.compare_gru_inputs import features

RUN_L = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
TARGET_SPREAD = 0.43                                    # far_boxed_151823, runs/eval-silky/gru_inputs_t1.json
BURST = (160, 90)                                       # runs/eval-silky/bursty_thin.json


def polarity_runs(n, share, mean_len, rng):
    """n polarities as alternating ON / OFF runs keeping the ON share."""
    share = min(max(share, 0.05), 0.95)
    out = np.empty(n, np.float32)
    i, on = 0, rng.random() < share
    while i < n:
        mean = max(mean_len * (share if on else 1 - share) / 0.5, 1.0)
        k = int(rng.geometric(1 / mean))
        out[i:i + k] = 1.0 if on else 0.0
        i += k
        on = not on
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    pipe = ev.pipelines()["silky"]
    rows = json.loads(Path("runs/blade/box_rows_live_train.json").read_text())["rows"]
    pick = [r for r in rows if r["classes"] and r["on_drone"] and r["side"] is not None and 10 <= r["side"] < 20]
    pick = [pick[i] for i in sorted(rng.choice(len(pick), min(bt.N_WINDOWS, len(pick)), replace=False))]
    cache, windows = {}, []
    for r in sorted(pick, key=lambda r: (r["sequence"], r["w0"])):
        windows.append((r, *bt.window_events(cache, r["sequence"], r["w0"], r["box"])))
    thinned = []                                        # the two thinnings, fixed for every L
    for r, x, y, t, p in windows:
        m_rand = rng.random(len(t)) < bt.KEEP
        m_burst = bt.bursty_mask(t, r["w0"], *BURST, rng)
        thinned.append({"random": m_rand, "bursty": m_burst})

    def with_runs(i, kind, L):
        r, x, y, t, p = windows[i]
        m = thinned[i][kind]
        pp = p[m].copy()
        if L is not None and len(pp):
            pp = polarity_runs(len(pp), float(pp.mean()), L, rng)
        return r, x[m], y[m], t[m], pp

    grid = {}
    for L in RUN_L:
        fs = [features(t, pp, x, y, r["box"], r["w0"]) for i in range(min(200, len(windows)))
              for r, x, y, t, pp in [with_runs(i, "bursty", L)] if len(t) > 1]
        grid[L] = bt.med(fs, "packet_on_std")
    L = min(grid, key=lambda k: abs(grid[k] - TARGET_SPREAD))
    print(f"run length matched on packet ON share spread: L = {L} ({grid[L]:.3f}; grid {grid})", flush=True)

    out = {}
    for kind in ("random", "bursty"):
        for runs in (None, L):
            fs = []
            for i in range(len(windows)):
                r, x, y, t, pp = with_runs(i, kind, runs)
                f = features(t, pp, x, y, r["box"], r["w0"])
                from src.bench_latency import gru_score
                f["score"] = float(gru_score(pipe.gru, pipe.stats, t, pp, x, y, r["box"], r["w0"])) if len(t) else None
                fs.append(f)
            name = f"{kind}{'' if runs is None else ' + polarity runs'}"
            out[name] = {**{k: bt.med(fs, k) for k in ("events_per_px", "on_share", "packet_on_std", "gap_cv",
                                                       "max_gap_ms", "score")},
                         "gru_fires": float(np.mean([f["score"] is not None and f["score"] > pipe.threshold for f in fs]))}
            print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    report = {"windows": len(windows), "keep": bt.KEEP, "burst_ms": BURST, "run_length": L, "grid": grid,
              "target_packet_on_spread": TARGET_SPREAD, "gru_threshold": pipe.threshold, "summary": out}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
