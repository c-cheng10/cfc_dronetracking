"""Plan E11: the live-demo loop replayed on Phase 3 validation (finder -> GRU -> 3-of-4 vote -> tracker).

python -m src.demo_replay --out FILE      (needs runs/finder-fusion-cache/val_phase1.pkl from src/finder_fusion.py cache)

At each 30 Hz step, the ground truth is each drone's annotation nearest the step (within half a step).
- on-drone: share of (step, annotated drone) pairs where a shown box's centre lies inside the drone's box grown by 25 px
- off-drone: seconds per camera-minute of shown boxes whose centre lies inside no grown drone box (per box)
Two displays: the tracker (handoff rule, 1 s alarm timeout), and the latest voted alarm's box shown for 0.25 s.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src import finder_cnn
from src import phase1_find as finder
from src.finder_fusion import GRU, any_vote, load_set, scores_of, split_like
from src.tracker import FAST_STEP_US, GROW_PX, STEP_US, Tracker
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


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


DISPLAYS = ("tracker", "fast", "alarms only")          # "tracker" is rule "handoff" (E11); "fast" is plan E15


def replay(res, scores, threshold, ev, tracks):
    x, y, t = ev
    c = res["cands"]
    confirmed = any_vote(c, scores > threshold)
    alarms = sorted(((int(res["win_starts"][int(w)]) + finder.WIN_US, row[1:5], s)
                     for w, row, s, v in zip(c[:, 0], c, scores, confirmed) if v), key=lambda r: r[0])
    trackers = {"tracker": Tracker("handoff"), "fast": Tracker("fast")}
    nxt = {"tracker": 0, "fast": 0}
    last_alarm = None
    counts = {d: {"covered": 0, "drone_steps": 0, "off_steps": 0, "iou": 0.0, "errors": []} for d in DISPLAYS}
    step_ms = []
    shown = {"tracker": [], "fast": []}
    a = 0
    for now in range(FAST_STEP_US, int(t[-1]) + 1, FAST_STEP_US):
        scoring = now % STEP_US == 0                    # 3 * FAST_STEP_US == STEP_US
        for d, period in (("tracker", STEP_US), ("fast", FAST_STEP_US)):
            if now % period:
                continue
            while nxt[d] < len(alarms) and alarms[nxt[d]][0] <= now:
                trackers[d].alarm(*alarms[nxt[d]])
                nxt[d] += 1
            i0, i1 = np.searchsorted(t, [now - STEP_US, now])
            t0 = time.perf_counter()
            shown[d] = [k.box for k in trackers[d].step(now, x[i0:i1], y[i0:i1])]
            if d == "fast":
                step_ms.append((time.perf_counter() - t0) * 1e3)
        if not scoring:
            continue
        while a < len(alarms) and alarms[a][0] <= now:
            last_alarm = alarms[a]
            a += 1
        boxes = {**shown, "alarms only": [] if last_alarm is None or now - last_alarm[0] > 250_000
                 else [np.asarray(last_alarm[1], float)]}
        gt = ground_truth(tracks, now)
        for display, bs in boxes.items():
            centres = [(b[:2] + b[2:]) / 2 for b in bs]
            hits = [inside(cc, gt) for cc in centres]
            n = counts[display]
            n["off_steps"] += sum(not any(h) for h in hits)
            n["drone_steps"] += len(gt)
            for j, g in enumerate(gt):
                covering = [i for i, h in enumerate(hits) if h[j]]
                n["covered"] += bool(covering)
                n["iou"] += max((iou(b, g) for b in bs), default=0.0)
                if covering:
                    gc = (np.asarray(g[:2]) + np.asarray(g[2:])) / 2
                    n["errors"].append(float(min(np.hypot(*(centres[i] - gc)) for i in covering)))
    return counts, (int(t[-1]) // STEP_US) * STEP_US / 60e6, step_ms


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
    keys = ("covered", "drone_steps", "off_steps", "iou")
    totals = {s: {d: {k: 0 for k in keys} | {"errors": []} for d in DISPLAYS} for s in SEEDS}
    minutes = 0.0
    per_recording = {}
    step_ms = []
    for i, res in enumerate(results):
        x, y, t, _ = finder_cnn.load_events(res["name"])
        hot = finder.hot_pixel_mask(x, y, t, prm["hot_frac"])
        cold = ~hot[y * finder.WIDTH + x]
        ev, tracks = (x[cold], y[cold], t[cold]), finder.load_tracks(res["name"])
        classes = sorted({g["cls"] for g in tracks.values()})
        per_recording[res["name"]] = {"class": classes[0] if len(classes) == 1 else "mixed", "seeds": {}}
        for s in SEEDS:
            assert by_seed[s][i]["name"] == res["name"]
            got, m, ms = replay(by_seed[s][i], scores[s][i], meta[s]["threshold"], ev, tracks)
            step_ms += ms
            per_recording[res["name"]]["seeds"][s] = {d: {k: got[d][k] for k in keys} for d in got} | {"minutes": m}
            for d in got:
                for k in keys:
                    totals[s][d][k] += got[d][k]
                totals[s][d]["errors"] += got[d]["errors"]
        minutes += m
        print(f"{res['name']} done", flush=True)
    report = {"minutes": minutes, "seeds": {}, "recordings": per_recording,
              "fast_step_ms": {"mean": float(np.mean(step_ms)), "p95": float(np.percentile(step_ms, 95)),
                               "max": float(np.max(step_ms))}}
    for s in SEEDS:
        report["seeds"][s] = {d: {"on_drone": v["covered"] / v["drone_steps"],
                                  "off_drone_s_per_min": v["off_steps"] * STEP_US / 1e6 / minutes,
                                  "iou": v["iou"] / v["drone_steps"],
                                  "centre_error_px": float(np.median(v["errors"])) if v["errors"] else None}
                              for d, v in totals[s].items()}
    ms = lambda vals: f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}"
    for d in DISPLAYS:
        get = lambda k: [report["seeds"][s][d][k] for s in SEEDS]
        print(f"{d:12} on-drone {ms(get('on_drone'))}   IoU {ms(get('iou'))}   centre error {np.mean(get('centre_error_px')):.1f} px"
              f"   off-drone box {np.mean(get('off_drone_s_per_min')):.2f} s per min")
    for a_, b_ in (("tracker", "alarms only"), ("fast", "tracker")):
        for k in ("on_drone", "iou"):
            diff = [report["seeds"][s][a_][k] - report["seeds"][s][b_][k] for s in SEEDS]
            print(f"{a_} - {b_}, {k}: {np.mean(diff):+.3f} ± {np.std(diff, ddof=1):.3f} (paired, {sum(v > 0 for v in diff)}/5 higher)")
    print(f"fast step: mean {report['fast_step_ms']['mean']:.3f} ms, p95 {report['fast_step_ms']['p95']:.3f} ms, max {report['fast_step_ms']['max']:.2f} ms")
    for cls in sorted({r["class"] for r in per_recording.values()}):          # plan E12
        recs = [r for r in per_recording.values() if r["class"] == cls]
        for d in DISPLAYS:
            agg = lambda k, s: sum(r["seeds"][s][d][k] for r in recs) / max(sum(r["seeds"][s][d]["drone_steps"] for r in recs), 1)
            on, io = [agg("covered", s) for s in SEEDS], [agg("iou", s) for s in SEEDS]
            print(f"  {cls:20} ({len(recs)} rec) {d:12} on-drone {np.mean(on):.3f} ± {np.std(on, ddof=1):.3f}   IoU {np.mean(io):.3f}")
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
