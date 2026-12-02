"""What the GRU sees in our camera's drone boxes against converted FRED's, and which difference moves its score.
Handoff: docs/HANDOFF_silkyev_dataset_2026-12-01.md ("little drop" branch). Needs runs/eval-silky/t1_sizes_val.rows.json
from src/eval_silky_sizes.py.

python -m src.compare_gru_inputs --converted data/FRED_silky/t1 --out runs/eval-silky/gru_inputs_t1.json

The live GRU (time_gru seed 0) reads, per window, the events inside the CNN box as up to 500 packets: the gap before
each packet (ms) and its ON share, plus log(events in box). Per window this reports: events in box, events per box
pixel, ON share, the packets' gap coefficient of variation (std / mean), the longest gap, the share of 5 ms bins holding
an event, and the GRU score, recomputed here (for our clips it must match the live CSV).
- ours: every boxed window of experiments/silkyev/clips/*.npz, with the live box;
- FRED: converted validation windows whose drone is 10-20 px on our camera and whose CNN box is on it.
Then, on our clips' boxed windows, one input at a time is moved towards FRED's and the GRU rescored:
- background: uniform random events added inside the box at converted FRED's background rate (silky_convert --calibrate
  at threshold 1: 3.77 events per pixel per second), random polarity;
- on_share: polarities redrawn to FRED's median ON share;
- count: every event repeated k times, jittered by up to 1 ms, so events per box pixel reach FRED's median.
Last, the reverse: converted FRED's drone-box events thinned at random to 50, 25, 15 and 10% (15% is our far drone's
yield per box pixel) and rescored. Per-packet ON share spread (packet_on_std) and events per packet are reported too: redrawing polarities keeps the
window's ON share but flattens its packet-to-packet swings.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import eval_silky as ev
from src import phase1_find as finder
from src.bench_latency import gru_score
from src.data import silky_convert as silky
from src.data.event_packets import packets_from_events

FRED_BACKGROUND = 3.77          # events/px/s, converted FRED at threshold 1 (runs/eval-silky/calibrate.txt)
SIDE = (10, 20)
THIN = (0.5, 0.25, 0.15, 0.1)  # FRED drone-box events kept; 0.15 is our far drone's yield (4.4 against 29 per px)


def features(t, p, x, y, box, w0):
    inside = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
    tt, pp = (t[inside] - w0) / 1000.0, p[inside]
    n = int(inside.sum())
    area = max(box[2] - box[0], 1) * max(box[3] - box[1], 1)
    out = {"events": n, "events_per_px": n / area, "box_px": float(area), "on_share": float(pp.mean()) if n else None}
    if n > 1:
        pk = packets_from_events(tt, pp, np.zeros(n, np.float32), np.zeros(n, np.float32))
        gaps = pk[:, 0]
        out |= {"packet_on_std": float(pk[:, 1].std()), "packet_size": int(np.ceil(n / len(pk))),
                "gap_cv": float(gaps.std() / max(gaps.mean(), 1e-9)), "max_gap_ms": float(gaps.max()),
                "busy_5ms": float(len(np.unique((tt // 5).astype(int))) / (finder.WIN_US / 5000))}
    return out


def ours(pipe):
    rows = []
    for f in sorted(Path("experiments/silkyev/clips").glob("*.npz")):
        d = np.load(f)
        x, y, t, p = (d["x"].astype(np.int32), d["y"].astype(np.int32), d["t"].astype(np.int64),
                      d["p"].astype(np.float32))
        for w in d["windows"]:
            w0, box, live = int(w[0]), w[1:5], w[6]
            if np.isnan(box[0]) or w0 + finder.WIN_US > t[-1] + 1:
                continue
            a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
            args = (t[a:b], p[a:b], x[a:b], y[a:b])
            score = float(gru_score(pipe.gru, pipe.stats, *args, box, w0))
            rows.append({"clip": f.stem, "w0": w0, "box": box.tolist(), "live_score": float(live), "score": score,
                         **features(args[0], args[1], args[2], args[3], box, w0), "_ev": args})
    return rows


def fred(pipe, converted, rng):
    saved = json.loads(Path("runs/eval-silky/t1_sizes_val.rows.json").read_text())["silky"]
    by_seq = {}
    for r in saved:
        by_seq.setdefault(r["sequence"], []).append(r)
    out = []
    for name, rs in by_seq.items():
        x, y, t, p = ev.load(converted, name)
        for i, r in enumerate(rs):
            if not (r["on_drone"] and r["side_ours"] is not None and SIDE[0] <= r["side_ours"] < SIDE[1]):
                continue
            w0 = i * finder.HOP_US
            a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
            box, _, score = pipe.window(x[a:b], y[a:b], t[a:b], p[a:b], w0)
            if box is None:                                     # eval_silky boxed it; should not happen
                continue
            feat = features(t[a:b], p[a:b], x[a:b], y[a:b], box, w0)
            thinned = {}
            for keep in THIN:                                   # every box event kept with this probability
                inside = (x[a:b] >= box[0]) & (x[a:b] < box[2]) & (y[a:b] >= box[1]) & (y[a:b] < box[3])
                k = ~inside | (rng.random(b - a) < keep)
                thinned[str(keep)] = float(gru_score(pipe.gru, pipe.stats, t[a:b][k], p[a:b][k], x[a:b][k], y[a:b][k], box, w0))
            out.append({"sequence": name, "w0": w0, "classes": r["classes"], "score": score, "thinned": thinned, **feat})
    return out


def shifted(pipe, row, kind, fred_med, rng):
    t, p, x, y = (v.copy() for v in row["_ev"])
    box, w0 = np.asarray(row["box"]), row["w0"]
    inside = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
    if kind == "background":
        k = rng.poisson(FRED_BACKGROUND * row["box_px"] * finder.WIN_US / 1e6)
        t = np.concatenate([t, w0 + rng.integers(0, finder.WIN_US, k)])
        x = np.concatenate([x, rng.integers(int(np.ceil(box[0])), int(box[2]), k)]).astype(np.int32)
        y = np.concatenate([y, rng.integers(int(np.ceil(box[1])), int(box[3]), k)]).astype(np.int32)
        p = np.concatenate([p, rng.integers(0, 2, k).astype(np.float32)])
    elif kind == "on_share":
        p[inside] = (rng.random(inside.sum()) < fred_med["on_share"]).astype(np.float32)
    elif kind == "count":
        reps = max(1, int(round(fred_med["events_per_px"] / max(row["events_per_px"], 1e-9))))
        idx = np.flatnonzero(inside)
        extra = np.repeat(idx, reps - 1)
        t = np.concatenate([t, np.clip(t[extra] + rng.integers(-1000, 1001, len(extra)), w0, w0 + finder.WIN_US - 1)])
        x, y, p = (np.concatenate([v, v[extra]]) for v in (x, y, p))
    order = np.argsort(t, kind="stable")
    t, p, x, y = t[order], p[order], x[order], y[order]
    return float(gru_score(pipe.gru, pipe.stats, t, p, x, y, box, w0)), features(t, p, x, y, box, w0)


def med(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return float(np.median(v)) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--converted", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    pipe = ev.pipelines()["silky"]
    rng = np.random.default_rng(0)
    our_rows, fred_rows = ours(pipe), fred(pipe, args.converted, rng)
    keys = ("events", "events_per_px", "box_px", "on_share", "packet_on_std", "packet_size", "gap_cv", "max_gap_ms", "busy_5ms", "score")
    fred_med = {k: med(fred_rows, k) for k in keys}
    report = {"fred_10_20px": {"windows": len(fred_rows), **fred_med,
                               "p10_score": float(np.percentile([r["score"] for r in fred_rows], 10)),
                               "thinned": {k: {"median_score": med([{"s": r["thinned"][k]} for r in fred_rows], "s"),
                                               "share_above_threshold": float(np.mean([r["thinned"][k] > pipe.threshold
                                                                                      for r in fred_rows]))}
                                           for k in map(str, THIN)},
                               "share_above_threshold": float(np.mean([r["score"] > pipe.threshold for r in fred_rows]))},
              "ours": {}, "shifts": {}}
    for clip in sorted({r["clip"] for r in our_rows}):
        rs = [r for r in our_rows if r["clip"] == clip]
        report["ours"][clip] = {"windows": len(rs), **{k: med(rs, k) for k in keys},
                                "max_live_score_diff": max(abs(r["score"] - r["live_score"]) for r in rs)}
        for kind in ("background", "on_share", "count"):
            res = [shifted(pipe, r, kind, fred_med, rng) for r in rs]
            report["shifts"].setdefault(clip, {})[kind] = {
                "median_score": med([{"s": s} for s, _ in res], "s"),
                **{k: med([f for _, f in res], k) for k in ("events_per_px", "on_share", "packet_on_std", "gap_cv", "max_gap_ms", "busy_5ms")}}
    print(json.dumps(report, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
