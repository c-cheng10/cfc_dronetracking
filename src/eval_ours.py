"""Test the pipeline on our own December 4 footage (runs 2 and 3), labelled by Max and checked against the events.
Results and reasons: docs/RESULTS_ours_2026-12-05.md.

python -m src.eval_ours rows --models live --out runs/ours/live.json          # every window through the pipeline
python -m src.eval_ours score --rows runs/ours/live.json                        # recall on drone windows, false alarms

Recordings (read with src/evt3.py, no OpenEB; "new runs/live/" on this Mac):
- run 2, 20261204-150109, 15:01:09-15:17:07: before the flight (it started 15:19:30), so drone-free. Only Max's kept
  stretches count (experiments/recordings/20261204-150109_cuts.json); the cuts are people close to the lens.
- run 3, 20261204-151756: drone-free before takeoff (window ending by 88.0 s; takeoff at 88.3 s by the synced flight
  log, src/flight_sync.py). In flight, Max's boxes (experiments/labels/20261204-151756_coordinates.txt).

Window categories, fixed before any model was scored:
- drone: a run-3 window in flight with the drone labelled in at least 12 of its frames, whose label box (the union of
  its frames' boxes) widened by half its side (at least 8 px) holds at least MIN_EVENTS events and is at least
  MIN_CONTRAST times denser than the ring around it (the widened box grown by its side again). That is, the events
  show something at Max's box. About 3% of the flight: above about 1 m the events show no sign of the drone (docs/RESULTS_ours_2026-12-05.md).
- unseen: in flight, labelled, but the events show nothing at the box. Counted as neither drone nor background;
  alarms there are reported apart.
- background: run 2's kept stretches and run 3 before takeoff.
- excluded: run 3 after the landing (878 s on, the landed drone in view) and run 2's cuts.
Run 4 (20261205-161704, December 5, focus at the focus_check peak, iris f/1.4): two flights, 84.3-379.7 s (ended in a
tree, off screen) and 725.1-782.9 s, by their synced DJI logs (GPS). In flight: drone or unseen as above, from Max's
boxes; before takeoff and between the flights: background; after the second landing: excluded.

Per window, every model set runs as src/live_demo.py does at 640x480 (fred=False): the CNN's top box, the GRU's score,
and the blade FFT inside that box. The alarm rules run over every window in time order (the vote over the last 4,
E18 per track), then are scored by category. A box is on the drone when its centre lies inside the label box widened
by its side, or their IoU passes 0.1.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from src import phase1_find as finder
from src.blade_detector import BladeDetector
from src.evt3 import read_evt3

RAW_DIR = Path("new runs/live")
CACHE = Path("runs/label")
W, H = 640, 480
MIN_EVENTS, MIN_CONTRAST = 50, 2.0
TAKEOFF_LAST_W_END, LANDING_S = 88.0, 877.9
RUN2, RUN3, RUN4 = "20261204-150109", "20261204-151756", "20261205-161704"
RECORDINGS = (RUN2, RUN3, RUN4)
# run 4 (December 5): two flights, synced to their DJI logs (src/flight_sync.py, GPS): takeoff to the log's end
FLIGHTS_S = {RUN4: ((84.3, 379.7), (725.1, 782.9))}
MODELS = {
    "live": {"gru": "runs/phase3-2026-11-24/lr0.01/time_gru", "detector": "runs/fred-detector-phase3",
             "e18": "runs/sequential/live_e18.json", "fft": "runs/blade/box_t1_live.json"},
    "thin": {"gru": "runs/silky-t1/thin-gru", "detector": "runs/silky-t1/thin-detector",
             "e18": "runs/sequential/thin_e18.json", "fft": "runs/blade/box_t1_thin.json"},
    "freq": {"gru": "runs/silky-t1/freq-gru", "detector": "runs/silky-t1/thin-detector",
             "e18": None, "fft": "runs/blade/box_t1_thin.json"},
    "look": {"gru": "runs/silky-t1/look-gru", "detector": "runs/silky-t1/thin-detector",
             "e18": None, "fft": "runs/blade/box_t1_thin.json"},
}


def events(stamp):
    cache = CACHE / f"{stamp}_events_mac.npy"
    if cache.is_file():
        ev = np.load(cache)
        return ev["x"].astype(np.int32), ev["y"].astype(np.int32), ev["p"].astype(np.float32), ev["t"]
    x, y, p, t = read_evt3(RAW_DIR / f"{stamp}.raw")
    ev = np.empty(len(t), [("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<i8")])
    ev["x"], ev["y"], ev["p"], ev["t"] = x, y, p, t
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, ev)
    return x.astype(np.int32), y.astype(np.int32), p.astype(np.float32), t


def load_labels(stamp=RUN3):
    rows = []
    for line in open(f"experiments/labels/{stamp}_coordinates.txt"):
        ts, rest = line.split(":", 1)
        rows.append([float(ts), *[float(s) for s in rest.split(",")[:4]]])
    return np.array(rows)


def categories(stamp, starts, x, y, t, labels):
    """Per window start (us): (category, label box or None, events near the label box, contrast)."""
    out = []
    if stamp == RUN2:
        kept = json.loads(Path(f"experiments/recordings/{RUN2}_cuts.json").read_text())["kept_s"]
        for w0 in starts:
            a, b = w0 / 1e6, (w0 + finder.WIN_US) / 1e6
            out.append(("background" if any(k0 <= a and b <= k1 for k0, k1 in kept) else "excluded", None, 0, None))
        return out
    lt = labels[:, 0]
    for w0 in starts:
        a, b = w0 / 1e6, (w0 + finder.WIN_US) / 1e6
        if stamp == RUN4:
            flights = FLIGHTS_S[RUN4]
            if b > flights[-1][1]:
                out.append(("excluded", None, 0, None))   # after the last flight: the landed drone in view
                continue
            if not any(a < f1 and b > f0 for f0, f1 in flights):
                out.append(("background", None, 0, None))  # before takeoff, or between flights (drone off screen)
                continue
        elif b <= TAKEOFF_LAST_W_END:
            out.append(("background", None, 0, None))
            continue
        elif b > LANDING_S:
            out.append(("excluded", None, 0, None))
            continue
        i0, i1 = np.searchsorted(lt, [a, b])
        if i1 - i0 < finder.MIN_GT_FRAMES:
            out.append(("excluded", None, 0, None))       # in flight but not labelled here: neither
            continue
        bx = np.array([labels[i0:i1, 1].min(), labels[i0:i1, 2].min(), labels[i0:i1, 3].max(), labels[i0:i1, 4].max()])
        side = max(bx[2] - bx[0], bx[3] - bx[1])
        pad = max(side / 2, 8)
        wb = bx + [-pad, -pad, pad, pad]
        ring = wb + [-side - pad, -side - pad, side + pad, side + pad]
        j0, j1 = np.searchsorted(t, [w0, w0 + finder.WIN_US])
        xs, ys = x[j0:j1], y[j0:j1]
        inside = (xs >= wb[0]) & (xs < wb[2]) & (ys >= wb[1]) & (ys < wb[3])
        in_ring = (xs >= ring[0]) & (xs < ring[2]) & (ys >= ring[1]) & (ys < ring[3]) & ~inside
        area_in = (wb[2] - wb[0]) * (wb[3] - wb[1])
        area_ring = (ring[2] - ring[0]) * (ring[3] - ring[1]) - area_in
        contrast = (inside.sum() / area_in) / max(in_ring.sum() / area_ring, 1e-9) if in_ring.sum() else float("inf")
        seen = inside.sum() >= MIN_EVENTS and contrast >= MIN_CONTRAST
        out.append(("drone" if seen else "unseen", bx.tolist(), int(inside.sum()), float(min(contrast, 1e6))))
    return out


def rows(args):
    from src.live_demo import Pipeline
    spec = MODELS[args.models]
    pipe = Pipeline("cnn", W, H, False, 1, None, spec["gru"], spec["detector"])
    blade = BladeDetector(W, H)
    out = []
    for stamp in args.recs:
        labels = load_labels(stamp if stamp != RUN2 else RUN3)
        x, y, p, t = events(stamp)
        starts = np.arange(0, int(t[-1]) - finder.WIN_US + 1, finder.HOP_US)
        cats = categories(stamp, starts, x, y, t, labels)
        for w0, (cat, lbox, n_near, contrast) in zip(starts, cats):
            a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
            box, n, score = pipe.window(x[a:b], y[a:b], t[a:b], p[a:b], int(w0))
            fft = hz = None
            if box is not None:
                fft, hz, _ = blade.box_score(x[a:b], y[a:b], t[a:b], int(w0), box)
            out.append({"rec": stamp, "w0": int(w0), "cat": cat, "label_box": lbox, "near": n_near, "contrast": contrast,
                        "box": None if box is None else [round(float(v), 1) for v in box], "n": int(n),
                        "gru": None if score is None else float(score), "fft": fft, "fft_hz": hz})
        print(f"{stamp}: {len(starts)} windows; " + ", ".join(f"{c} {sum(r['cat'] == c for r in out if r['rec'] == stamp)}"
                                                       for c in ("drone", "unseen", "background", "excluded")), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"models": args.models, **spec, "gru_threshold": pipe.threshold, "rows": out}) + "\n")


def on_drone(box, lbox):
    if box is None or lbox is None:
        return False
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(lbox[2] - lbox[0], lbox[3] - lbox[1])
    if lbox[0] - side <= cx <= lbox[2] + side and lbox[1] - side <= cy <= lbox[3] + side:
        return True
    return float(finder.iou(np.asarray(box, float)[None], np.asarray(lbox, float)[None])[0, 0]) > finder.IOU_MATCH


def alarms(rs, theta, e18_h=None, fft_thr=None):
    """Per row: GRU alarm, FFT alarm, vote (3 of 4 of GRU-or-nothing), E18 (if h), in each recording's time order."""
    from src.sequential import E18
    out, fired, seq, last = [], deque(maxlen=4), None, None
    for r in rs:
        if r["rec"] != last:
            fired.clear()
            seq = E18(theta, e18_h) if e18_h is not None else None
            last = r["rec"]
        g = r["gru"] is not None and r["gru"] > theta
        f = fft_thr is not None and r["fft"] is not None and r["fft"] > fft_thr
        fired.append(g)
        v = g and sum(fired) >= 3
        e = seq.update(r["box"], r["gru"], None)[2] if seq is not None else None
        out.append({"gru": g, "fft": f, "vote": v, "e18": e})
    return out


def summarise(rs, al):
    minutes = lambda cat: sum(r["cat"] == cat for r in rs) * finder.HOP_US / 60e6
    out = {}
    drone = [i for i, r in enumerate(rs) if r["cat"] == "drone"]
    out["drone_windows"] = len(drone)
    out["boxed_on_drone"] = round(float(np.mean([on_drone(rs[i]["box"], rs[i]["label_box"]) for i in drone])), 4) if drone else None
    for k in ("gru", "fft", "vote", "e18"):
        if al[0][k] is None:
            continue
        out[f"{k}_on_drone"] = round(float(np.mean([al[i][k] and on_drone(rs[i]["box"], rs[i]["label_box"])
                                                    for i in drone])), 4) if drone else None
        for cat in ("background", "unseen"):
            m = minutes(cat)
            out[f"{k}_alarms_per_min_{cat}"] = round(sum(al[i][k] for i, r in enumerate(rs) if r["cat"] == cat) / m, 2) if m else None
    out["background_minutes"] = round(minutes("background"), 2)
    out["unseen_minutes"] = round(minutes("unseen"), 2)
    g = [rs[i]["gru"] for i in drone if rs[i]["gru"] is not None and on_drone(rs[i]["box"], rs[i]["label_box"])]
    out["median_gru_on_drone"] = round(float(np.median(g)), 3) if g else None
    return out


def score(args):
    data = json.loads(args.rows.read_text())
    rs, theta = data["rows"], data["gru_threshold"]
    e18_h = json.loads(Path(data["e18"]).read_text())["h"] if data.get("e18") else None
    fft_thr = json.loads(Path(data["fft"]).read_text())["threshold"] if data.get("fft") else None
    al = alarms(rs, theta, e18_h, fft_thr)
    result = {"models": data["models"], "gru_threshold": theta, "e18_h_fred": e18_h, "fft_threshold_fred": fft_thr,
              "fred_thresholds": summarise(rs, al)}
    # thresholds set on our own background: run 2 only; checked on run 3 (drone windows and the pre-takeoff minute)
    bg2 = [r for r in rs if r["rec"] == RUN2 and r["cat"] == "background"]
    r3 = [r for r in rs if r["rec"] == RUN3]
    mins2 = len(bg2) * finder.HOP_US / 60e6
    if args.fa_per_min and mins2:
        k = int(args.fa_per_min * mins2)
        ffts = np.sort([r["fft"] for r in bg2 if r["fft"] is not None])[::-1]
        fft_ours = float(ffts[k]) if k < len(ffts) else 0.0
        h_ours = None
        if e18_h is not None or True:
            run2 = [r for r in rs if r["rec"] == RUN2]
            for h in np.round(np.arange(0, 40.0001, 0.05), 2):
                a2 = alarms(run2, theta, h, None)
                if sum(a["e18"] for a, r in zip(a2, run2) if r["cat"] == "background") / mins2 <= args.fa_per_min:
                    h_ours = float(h)
                    break
        al3 = alarms(r3, theta, h_ours, fft_ours)
        result["our_thresholds"] = {"fa_per_min_target": args.fa_per_min, "set_on": "run 2 background",
                                    "e18_h": h_ours, "fft_threshold": fft_ours, "run3": summarise(r3, al3)}
    print(json.dumps(result, indent=1))
    out = args.rows.with_name(args.rows.stem + "_score.json")
    out.write_text(json.dumps(result, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("rows", "score"))
    ap.add_argument("--models", choices=tuple(MODELS), default="live")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--recs", nargs="+", default=[RUN2, RUN3], help="rows: recordings to run (default December 4's)")
    ap.add_argument("--fa-per-min", type=float, default=1.0, help="score: false alarms per minute for our own thresholds")
    args = ap.parse_args()
    if args.command == "rows" and args.out is None:
        ap.error("rows needs --out")
    if args.command == "score" and args.rows is None:
        ap.error("score needs --rows")
    (rows if args.command == "rows" else score)(args)


if __name__ == "__main__":
    main()
