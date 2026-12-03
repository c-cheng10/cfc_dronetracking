"""The blade-frequency FFT inside the CNN's box, as a second alarm beside the GRU.
Why: docs/LIVE_DEMO_RESULTS_2026-11-30.md ("Blade-frequency detector"): searched over the whole frame, the FFT has to
beat the best of about 360 background cells and catches 6% of FRED drones; on our far clip the CNN already boxes the
drone and the GRU rejects it at -6 to -12, while the FFT of that box scores 5-11 near 300 Hz.

python -m src.blade_box rows --converted data/FRED_silky/t1 --sequences phase3-train --out runs/blade/box_rows_train.json
python -m src.blade_box rows --converted data/FRED_silky/t1 --sequences phase3-val --out runs/blade/box_rows_val.json
python -m src.blade_box fit --rows runs/blade/box_rows_train.json --out runs/blade/box_t1.json
python -m src.blade_box score --rows runs/blade/box_rows_val.json --fit runs/blade/box_t1.json --out runs/blade/box_t1_val.json

rows: every window of each converted recording through the live pipeline at 426x240 (src/eval_silky.py's "silky"
condition, --detector and --gru as the live demo would run them): the CNN's top box, the GRU's score, whether the box
is on a labelled drone (eval_silky's hit rule), and BladeDetector.box_score of that box.
fit: the box threshold is the score that boxes on no labelled drone exceed at FA_PER_MIN false alarms per minute, on
single-drone training recordings only (in two-drone recordings a second drone is often unlabelled; see
src/blade_detector.py). Validation is not used.
score: per drone window, the share where the box is on the drone and the GRU fires, the FFT fires, or either; false
alarms per minute for each; by drone size on our camera and by class.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from src import eval_silky as ev
from src import phase1_find as finder
from src.blade_detector import BladeDetector
from src.data import silky_convert as silky

FA_PER_MIN = 1.0
SIDES = ((0, 10), (10, 20), (20, 32), (32, 64), (64, 10_000))


def rows(args):
    pipe = ev.pipelines(args.gru, args.detector)["silky"]
    det = BladeDetector(silky.OUT_W, silky.OUT_H, args.mains)
    out = []
    for name in silky.sequences(args.sequences):
        x, y, t, p = ev.load(args.converted, name)
        tracks = silky.load_tracks(silky.sequence_root(args.converted, name))
        for w0 in np.arange(0, int(t[-1]) - finder.WIN_US + 1, finder.HOP_US):
            a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
            box, _, score = pipe.window(x[a:b], y[a:b], t[a:b], p[a:b], int(w0))
            gts = finder.gt_in_window(tracks, w0, w0 + finder.WIN_US)
            drones = [g for g in gts if g[3] >= finder.MIN_GT_FRAMES]
            on_any = on_drone = False
            fft = hz = None
            if box is not None:
                fft, hz, _ = det.box_score(x[a:b], y[a:b], t[a:b], int(w0), box)
                if gts:
                    ov = finder.iou(np.asarray(box, float)[None], np.array([g[2] for g in gts]))[0]
                    on_any = bool(ov.max() > finder.IOU_MATCH)
                    on_drone = any(ov[i] > finder.IOU_MATCH for i, g in enumerate(gts) if g[3] >= finder.MIN_GT_FRAMES)
            out.append({"sequence": name, "multi_drone": len(tracks) > 1, "w0": int(w0),
                        "classes": sorted({g[1] for g in drones}),
                        "side": float(max(max(g[2][2] - g[2][0], g[2][3] - g[2][1]) for g in drones)) if drones else None,
                        "boxed": box is not None, "box": None if box is None else [round(float(v), 1) for v in box],
                        "on_any": on_any, "on_drone": on_drone,
                        "gru": None if score is None else float(score), "gru_threshold": pipe.threshold,
                        "fft": fft, "fft_hz": hz})
        print(f"{name}: {len(out)} windows so far", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"gru": str(args.gru), "detector": str(args.detector), "rows": out}) + "\n")


def fit(args):
    data = json.loads(args.rows.read_text())
    rs = [r for r in data["rows"] if not r["multi_drone"]]
    minutes = len(rs) * finder.HOP_US / 60e6
    if not rs:
        raise ValueError("no single-drone recordings in these rows")
    neg = np.sort([r["fft"] for r in rs if r["boxed"] and not r["on_any"] and r["fft"] is not None])[::-1]
    k = int(FA_PER_MIN * minutes)
    threshold = float(neg[k]) if k < len(neg) else 0.0
    gru_fa = sum(r["gru"] is not None and r["gru"] > r["gru_threshold"] and not r["on_any"] for r in rs) / minutes
    result = {"threshold": threshold, "fa_per_min_target": FA_PER_MIN, "minutes": round(minutes, 2),
              "background_boxes": len(neg), "gru_fa_per_min_same_windows": round(gru_fa, 2),
              "recordings": sorted({r["sequence"] for r in rs}), "gru": data["gru"], "detector": data["detector"],
              "background_box_percentiles": {p: float(np.percentile(neg, p)) for p in (50, 90, 99)} if len(neg) else {}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


def summarise(rs, thr):
    """Per-window recall on drone windows and false alarms per minute, for the GRU, the box FFT and either; the 3-of-4
    vote is applied per recording, in window order."""
    def votes(rows, key):
        fired, out = deque(maxlen=4), []
        last = None
        for r in rows:
            if r["sequence"] != last:
                fired.clear()
                last = r["sequence"]
            a = key(r)
            fired.append(a)
            out.append(a and sum(fired) >= 3)
        return out
    gru = lambda r: r["gru"] is not None and r["gru"] > r["gru_threshold"]
    fft = lambda r: r["fft"] is not None and r["fft"] > thr
    either = lambda r: gru(r) or fft(r)
    minutes = len(rs) * finder.HOP_US / 60e6
    drone = [i for i, r in enumerate(rs) if r["classes"]]
    out = {"windows": len(rs), "drone_windows": len(drone),
           "boxed_on_drone": round(np.mean([rs[i]["on_drone"] for i in drone]), 4) if drone else None}
    for name, key in (("gru", gru), ("fft", fft), ("either", either)):
        v = votes(rs, key)
        out[name] = {"fired_on_drone": round(np.mean([rs[i]["on_drone"] and key(rs[i]) for i in drone]), 4) if drone else None,
                     "confirmed_on_drone": round(np.mean([rs[i]["on_drone"] and v[i] for i in drone]), 4) if drone else None,
                     "false_alarms_per_min": round(sum(key(r) and not r["on_any"] for r in rs) / minutes, 2)}
    return out


def score(args):
    data = json.loads(args.rows.read_text())
    thr = json.loads(args.fit.read_text())["threshold"]
    rs = data["rows"]
    result = {"fit": str(args.fit), "threshold": thr, "gru": data["gru"], "detector": data["detector"],
              "all": summarise(rs, thr),
              "single_drone_recordings": summarise([r for r in rs if not r["multi_drone"]], thr),
              "by_side": {}, "by_class": {}}
    for lo, hi in SIDES:
        sub = [r for r in rs if r["classes"] and lo <= r["side"] / 1 < hi]
        if sub:
            s = summarise(sub, thr)
            result["by_side"][f"{lo}-{hi}"] = {"drone_windows": s["drone_windows"], "boxed_on_drone": s["boxed_on_drone"],
                                               **{k: s[k]["fired_on_drone"] for k in ("gru", "fft", "either")}}
    for c in sorted({c for r in rs for c in r["classes"]}):
        s = summarise([r for r in rs if c in r["classes"]], thr)
        result["by_class"][c] = {"drone_windows": s["drone_windows"], **{k: s[k]["fired_on_drone"] for k in ("gru", "fft", "either")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("threshold", "all", "by_side")}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("rows", "fit", "score"))
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--sequences", nargs="+", default=["phase3-train"])
    ap.add_argument("--gru", type=Path)
    ap.add_argument("--detector", type=Path)
    ap.add_argument("--mains", type=int, default=60, choices=(50, 60))
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "rows" and args.converted is None:
        ap.error("rows needs --converted")
    if args.command in ("fit", "score") and args.rows is None:
        ap.error(f"{args.command} needs --rows")
    if args.command == "score" and args.fit is None:
        ap.error("score needs --fit")
    {"rows": rows, "fit": fit, "score": score}[args.command](args)


if __name__ == "__main__":
    main()
