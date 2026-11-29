"""Plan E11: the live-demo loop replayed on Phase 3 validation (finder -> GRU -> 3-of-4 vote -> tracker).

python -m src.demo_replay --out FILE      (needs runs/finder-fusion-cache/val_phase1.pkl from src/finder_fusion.py cache)

At each 30 Hz step, the ground truth is each drone's annotation nearest the step (within half a step).
- on-drone: share of (step, annotated drone) pairs where a shown box's centre lies inside the drone's box grown by 25 px
- off-drone: seconds per camera-minute of shown boxes whose centre lies inside no grown drone box (per box)
Two displays: the tracker (handoff rule, 1 s alarm timeout), and the latest voted alarm's box shown for 0.25 s.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import finder_cnn
from src import phase1_find as finder
from src.finder_fusion import GRU, any_vote, load_set, scores_of, split_like
from src.tracker import GROW_PX, STEP_US, Tracker
from src.train.cnn import SEEDS


def ground_truth(tracks, now):
    """Boxes of drones annotated within half a step of now."""
    out = []
    for g in tracks.values():
        j = np.searchsorted(g["t"], now)
        for k in (j - 1, j):
            if 0 <= k < len(g["t"]) and abs(int(g["t"][k]) - now) <= STEP_US // 2:
                out.append(g["box"][k])
                break
    return out


def inside(c, boxes):
    return [b[0] - GROW_PX <= c[0] <= b[2] + GROW_PX and b[1] - GROW_PX <= c[1] <= b[3] + GROW_PX for b in boxes]


def replay(res, scores, threshold, ev, tracks):
    x, y, t = ev
    c = res["cands"]
    confirmed = any_vote(c, scores > threshold)
    alarms = sorted(((int(res["win_starts"][int(w)]) + finder.WIN_US, row[1:5], s)
                     for w, row, s, v in zip(c[:, 0], c, scores, confirmed) if v), key=lambda r: r[0])
    tracker, a = Tracker("handoff"), 0
    last_alarm = None
    counts = {d: {"covered": 0, "drone_steps": 0, "off_steps": 0} for d in ("tracker", "alarms only")}
    steps = range(STEP_US, int(t[-1]) + 1, STEP_US)
    for now in steps:
        while a < len(alarms) and alarms[a][0] <= now:
            tracker.alarm(*alarms[a])
            last_alarm = alarms[a]
            a += 1
        i0, i1 = np.searchsorted(t, [now - STEP_US, now])
        shown = {"tracker": [k.centre for k in tracker.step(now, x[i0:i1], y[i0:i1])],
                 "alarms only": [] if last_alarm is None or now - last_alarm[0] > 250_000
                 else [(np.asarray(last_alarm[1][:2]) + np.asarray(last_alarm[1][2:])) / 2]}
        gt = ground_truth(tracks, now)
        for display, centres in shown.items():
            hits = [inside(cc, gt) for cc in centres]
            counts[display]["off_steps"] += sum(not any(h) for h in hits)
            counts[display]["drone_steps"] += len(gt)
            counts[display]["covered"] += sum(any(h[j] for h in hits) for j in range(len(gt)))
    return counts, len(steps) * STEP_US / 60e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--finder", choices=("phase1", "cnn"), default="phase1",
                        help="cnn: cached CNN boxes, 1 per window, detector seed N with GRU seed N (plan E14)")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    meta = {r["seed"]: r for r in json.loads((GRU / "results.json").read_text())["runs"]}
    sets = {s: load_set("val_phase1", None, 1) if args.finder == "phase1" else load_set("val", s, 1) for s in SEEDS}
    scores = {s: split_like(sets[s][0], scores_of("time_gru", GRU, s, sets[s][1], sets[s][2])) for s in SEEDS}
    by_seed = {s: sets[s][0] for s in SEEDS}
    results = by_seed[SEEDS[0]]
    prm = json.loads((finder.OUT / "phase1_find_params.json").read_text())
    totals = {s: {d: {"covered": 0, "drone_steps": 0, "off_steps": 0} for d in ("tracker", "alarms only")} for s in SEEDS}
    minutes = 0.0
    per_recording = {}
    for i, res in enumerate(results):
        x, y, t, _ = finder_cnn.load_events(res["name"])
        hot = finder.hot_pixel_mask(x, y, t, prm["hot_frac"])
        cold = ~hot[y * finder.WIDTH + x]
        ev, tracks = (x[cold], y[cold], t[cold]), finder.load_tracks(res["name"])
        classes = sorted({g["cls"] for g in tracks.values()})
        per_recording[res["name"]] = {"class": classes[0] if len(classes) == 1 else "mixed", "seeds": {}}
        for s in SEEDS:
            assert by_seed[s][i]["name"] == res["name"]
            got, m = replay(by_seed[s][i], scores[s][i], meta[s]["threshold"], ev, tracks)
            per_recording[res["name"]]["seeds"][s] = {**got, "minutes": m}
            for d in got:
                for k in got[d]:
                    totals[s][d][k] += got[d][k]
        minutes += m
        print(f"{res['name']} done", flush=True)
    report = {"minutes": minutes, "seeds": {}, "recordings": per_recording}
    for s in SEEDS:
        report["seeds"][s] = {d: {"on_drone": v["covered"] / v["drone_steps"],
                                  "off_drone_s_per_min": v["off_steps"] * STEP_US / 1e6 / minutes}
                              for d, v in totals[s].items()}
    for d in ("tracker", "alarms only"):
        on = [report["seeds"][s][d]["on_drone"] for s in SEEDS]
        off = [report["seeds"][s][d]["off_drone_s_per_min"] for s in SEEDS]
        print(f"{d:12} on-drone {np.mean(on):.3f} ± {np.std(on, ddof=1):.3f}   off-drone box {np.mean(off):.2f} ± {np.std(off, ddof=1):.2f} s per min")
    diff = [report["seeds"][s]["tracker"]["on_drone"] - report["seeds"][s]["alarms only"]["on_drone"] for s in SEEDS]
    print(f"tracker - alarms only, on-drone: {np.mean(diff):+.3f} ± {np.std(diff, ddof=1):.3f} (paired)")
    for cls in sorted({r["class"] for r in per_recording.values()}):          # plan E12
        recs = [r for r in per_recording.values() if r["class"] == cls]
        for d in ("tracker", "alarms only"):
            on = [sum(r["seeds"][s][d]["covered"] for r in recs) / max(sum(r["seeds"][s][d]["drone_steps"] for r in recs), 1) for s in SEEDS]
            off = [sum(r["seeds"][s][d]["off_steps"] for r in recs) * STEP_US / 1e6 / sum(r["seeds"][s]["minutes"] for r in recs) for s in SEEDS]
            print(f"  {cls:20} ({len(recs)} rec) {d:12} on-drone {np.mean(on):.3f} ± {np.std(on, ddof=1):.3f}   off-drone {np.mean(off):5.2f} s/min")
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
