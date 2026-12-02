"""Score the live pipeline (CNN finder -> time_gru seed 0 -> 3-of-4 vote), exactly as src/live_demo.py runs it, on
FRED recordings as recorded (frames halved, as the CNN was trained) and converted to our camera
(src/data/silky_convert.py). Handoff: docs/HANDOFF_silkyev_dataset_2026-12-01.md.

python -m src.eval_silky --check                                              # self-test, no data needed
python -m src.eval_silky --converted data/FRED_silky/t4 --out runs/eval-silky/t4_train.json
python -m src.eval_silky --converted data/FRED_silky/t4 --sequences phase3-val --out runs/eval-silky/t4_val.json

Per recording and condition, every 0.5 s window at 0.25 s steps:
- the CNN's top box and the GRU's score for it (Pipeline.window); alarm = score above the seed-0 threshold; voted =
  alarm and 3 of the last 4 windows alarmed (as live, with no skipped windows);
- the labelled drones' swept boxes (phase1_find.gt_in_window). A drone window has a drone annotated in at least
  MIN_GT_FRAMES of its frames; the box is on a drone when its IoU with that drone's swept box exceeds 0.1.
Reported per condition, pooled and per drone class: drone windows; share boxed on the drone; share where the GRU also
fired (per-window recall); share confirmed (voted, on the drone); false alarms per minute (alarm with the box on no
labelled drone); median GRU score when boxed on the drone; median drone box side in that condition's pixels.
Rules: choose nothing on phase3-val (the threshold comes from silky_convert --calibrate against our recordings), and
FRED's challenging split stays closed.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from src import phase1_find as finder
from src.data import silky_convert as silky

CONDITIONS = ("as_trained", "silky")


def load(root, name):
    ev = np.load(silky.sequence_root(root, name) / "Event/events.npy", mmap_mode="r")
    return (np.asarray(ev["x"]).astype(np.int32), np.asarray(ev["y"]).astype(np.int32),
            np.asarray(ev["t"]).astype(np.int64), np.asarray(ev["p"]).astype(np.float32))


def score_recording(pipe, ev, tracks):
    """One dict per window: classes of drone windows, drone box side, boxed on a drone, alarm, voted, score."""
    x, y, t, p = ev
    fired, rows = deque(maxlen=4), []
    for w0 in np.arange(0, int(t[-1]) - finder.WIN_US + 1, finder.HOP_US):
        a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
        box, _, score = pipe.window(x[a:b], y[a:b], t[a:b], p[a:b], int(w0))
        alarm = score is not None and score > pipe.threshold
        fired.append(alarm)
        gts = finder.gt_in_window(tracks, w0, w0 + finder.WIN_US)
        drones = [g for g in gts if g[3] >= finder.MIN_GT_FRAMES]
        on_any = on_drone = False
        if box is not None and gts:
            ov = finder.iou(np.asarray(box, float)[None], np.array([g[2] for g in gts]))[0]
            on_any = bool(ov.max() > finder.IOU_MATCH)
            on_drone = any(ov[i] > finder.IOU_MATCH for i, g in enumerate(gts) if g[3] >= finder.MIN_GT_FRAMES)
        rows.append({"classes": sorted({g[1] for g in drones}),
                     "side": float(max(max(g[2][2] - g[2][0], g[2][3] - g[2][1]) for g in drones)) if drones else None,
                     "on_any": on_any, "on_drone": on_drone, "alarm": alarm, "voted": alarm and sum(fired) >= 3,
                     "score": None if score is None else float(score)})
    return rows


def summarise(rows):
    drone = [r for r in rows if r["classes"]]
    minutes = len(rows) * finder.HOP_US / 60e6
    share = lambda k: round(sum(r[k] for r in drone) / len(drone), 4) if drone else None
    hits = [r["score"] for r in drone if r["on_drone"] and r["score"] is not None]
    return {"windows": len(rows), "drone_windows": len(drone), "boxed_on_drone": share("on_drone"),
            "gru_fired_on_drone": round(sum(r["on_drone"] and r["alarm"] for r in drone) / len(drone), 4) if drone else None,
            "confirmed_on_drone": round(sum(r["on_drone"] and r["voted"] for r in drone) / len(drone), 4) if drone else None,
            "false_alarms_per_min": round(sum(r["alarm"] and not r["on_any"] for r in rows) / minutes, 2) if minutes else None,
            "median_score_on_drone": round(float(np.median(hits)), 3) if hits else None,
            "median_drone_side_px": round(float(np.median([r["side"] for r in drone])), 1) if drone else None}


def evaluate(names, converted, pipes):
    out = {c: {"all": [], "by_class": {}} for c in CONDITIONS}
    for name in names:
        for cond in CONDITIONS:
            if cond == "as_trained":
                ev, tracks = load(finder.DATA, name), finder.load_tracks(name)
            else:
                root = silky.sequence_root(converted, name)
                ev, tracks = load(converted, name), silky.load_tracks(root)
            rows = score_recording(pipes[cond], ev, tracks)
            out[cond]["all"] += rows
            for r in rows:
                for c in r["classes"]:
                    out[cond]["by_class"].setdefault(c, []).append(r)
            s = summarise(rows)
            print(f"{name:10s} {cond:10s} drone windows {s['drone_windows']:4d}  boxed {s['boxed_on_drone']}  "
                  f"fired {s['gru_fired_on_drone']}  confirmed {s['confirmed_on_drone']}  FA/min {s['false_alarms_per_min']}  "
                  f"side {s['median_drone_side_px']}", flush=True)
    return {c: {"all": summarise(v["all"]), "by_class": {k: summarise(r) for k, r in sorted(v["by_class"].items())}}
            for c, v in out.items()}


def pipelines(gru=None, detector=None):
    """The live pipelines; gru and detector are run directories (default: the live demo's)."""
    from src.live_demo import DETECTOR, GRU, Pipeline
    gru, detector = gru or GRU, detector or DETECTOR
    return {"as_trained": Pipeline("cnn", silky.FRED_W, silky.FRED_H, True, 1, None, gru, detector),
            "silky": Pipeline("cnn", silky.OUT_W, silky.OUT_H, False, 1, None, gru, detector)}


def _check():
    """Plumbing on a synthetic recording: a pipeline that returns the labelled box must be on the drone in every drone
    window in both conditions, with the same windows; then the real pipeline runs a few windows if its models exist."""
    import tempfile
    from src.data.ecf_convert import OUT_DTYPE
    rng = np.random.default_rng(0)
    n, dur = 200_000, 3_000_000
    t = np.sort(rng.integers(0, dur, n))
    cx = 400 + (t / dur * 300).astype(int)                       # a 40x30 px blob crossing the frame
    x, y = cx + rng.integers(0, 40, n), 300 + rng.integers(0, 30, n)
    x[::3], y[::3] = rng.integers(0, silky.FRED_W, len(x[::3])), rng.integers(0, silky.FRED_H, len(y[::3]))
    p = rng.integers(0, 2, n)
    with tempfile.TemporaryDirectory() as tmp:
        src = silky.sequence_root(tmp + "/src", "train/1")
        (src / "Event").mkdir(parents=True)
        ev = np.empty(n, OUT_DTYPE)
        ev["x"], ev["y"], ev["p"], ev["t"] = x, y, p, t
        np.save(src / "Event/events.npy", ev)
        with open(src / "coordinates.txt", "w") as f:
            for k in range(0, dur, 33_333):
                c = 400 + k / dur * 300
                f.write(f"{k / 1e6:.6f}: {c:.1f}, 300.0, {c + 40:.1f}, 330.0, 1, DJI Mini 2\n")
        silky.convert_sequence("train/1", tmp + "/out", 1, src_root=tmp + "/src")

        class Oracle:                                           # returns the drone's swept box: must always be "on the drone"
            threshold = 0.0
            def __init__(self, tracks): self.tracks = tracks
            def window(self, x, y, t, p, w0):
                g = finder.gt_in_window(self.tracks, w0, w0 + finder.WIN_US)
                return (g[0][2] if g else None), len(x), 1.0

        rows = {}
        for cond, root, tracks in (("as_trained", tmp + "/src", silky.load_tracks(src)),
                                   ("silky", tmp + "/out", silky.load_tracks(silky.sequence_root(tmp + "/out", "train/1")))):
            rows[cond] = score_recording(Oracle(tracks), load(root, "train/1"), tracks)
        s = {c: summarise(r) for c, r in rows.items()}
        assert s["as_trained"]["drone_windows"] == s["silky"]["drone_windows"] > 0
        assert s["as_trained"]["boxed_on_drone"] == s["silky"]["boxed_on_drone"] == 1.0
        assert abs(s["as_trained"]["median_drone_side_px"] / s["silky"]["median_drone_side_px"] - silky.FACTOR) < 0.2
        print(f"ok: oracle boxes on the drone in all {s['silky']['drone_windows']} drone windows in both conditions; "
              f"drone side {s['as_trained']['median_drone_side_px']} px -> {s['silky']['median_drone_side_px']} px")
        try:
            pipes = pipelines()
        except Exception as e:                                  # models live under runs/ (not in git)
            print(f"skipped the real pipeline: {e}")
            return
        for cond, root in (("as_trained", tmp + "/src"), ("silky", tmp + "/out")):
            r = score_recording(pipes[cond], load(root, "train/1"), silky.load_tracks(silky.sequence_root(root, "train/1")))
            print(f"ok: real pipeline ran {len(r)} windows ({cond})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path, help="output root of silky_convert, e.g. data/FRED_silky/t4")
    ap.add_argument("--sequences", nargs="+", default=["phase3-train"], help="names, phase3-train or phase3-val")
    ap.add_argument("--out", type=Path, help="JSON summary")
    ap.add_argument("--gru", type=Path, help="GRU run directory (default: the live demo's)")
    ap.add_argument("--detector", type=Path, help="CNN run directory (default: the live demo's)")
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.converted is None:
        ap.error("--converted is required")
    names = silky.sequences(args.sequences)
    result = {"converted": str(args.converted), "sequences": names,
              "silky": json.loads((silky.sequence_root(args.converted, names[0]) / "silky.json").read_text()),
              "gru": str(args.gru), "detector": str(args.detector),
              **evaluate(names, args.converted, pipelines(args.gru, args.detector))}
    print(json.dumps({c: result[c]["all"] for c in CONDITIONS}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
