"""E18: a sequential-test (CUSUM) alarm per track instead of the 3-of-4 vote (docs/PLAN_overnight_2026-12-03.md).

python -m src.alarm_sequential --check
python -m src.alarm_sequential --out runs/overnight-2026-12-03/e18.json

CNN finder, 1 box per window, from the finder_fusion caches; frozen time_gru seed N with detector seed N; no retraining.
Per track: S = max(0, S + clip(score - theta, -4, 4)); a proposal is confirmed when its track's S >= h. h is calibrated
on train_oof (2-fold detectors) to match the 3-of-4 vote's false confirmations per minute there, and at 1 per minute.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import finder_fusion as ff

SEEDS = (0, 1, 2, 3, 4)
CLIP, RADIUS_PX, MAX_LAG = 4.0, 64.0, 2
GRID = np.round(np.arange(0, 40.0001, 0.05), 2)
HOP_S = 0.25


def cusum(c, s, theta):
    """Accumulated evidence S per proposal (S doesn't depend on h, so confirmed = S >= h for any h)."""
    w = c[:, 0].astype(int)
    cx, cy = (c[:, 1] + c[:, 3]) / 2, (c[:, 2] + c[:, 4]) / 2
    e = np.clip(s - theta, -CLIP, CLIP)
    out = np.zeros(len(c))
    tracks = []                                       # [last window, cx, cy, S]
    for win in np.unique(w):
        tracks = [t for t in tracks if win - t[0] <= MAX_LAG]
        used = set()
        for i in np.flatnonzero(w == win):
            best, best_d = None, None
            for k, t in enumerate(tracks):
                lag = win - t[0]
                d = np.hypot(cx[i] - t[1], cy[i] - t[2])
                if k not in used and 1 <= lag and d <= RADIUS_PX * lag and (best_d is None or d < best_d):
                    best, best_d = k, d
            if best is None:
                tracks.append([win, cx[i], cy[i], 0.0])
                best = len(tracks) - 1
            t = tracks[best]
            t[3] = max(0.0, t[3] + e[i])
            t[0], t[1], t[2] = win, cx[i], cy[i]
            used.add(best)
            out[i] = t[3]
    return out


def false_per_min(results, confirmed):
    false = sum(int((conf & (r["cands"][:, 8] < 0)).sum()) for r, conf in zip(results, confirmed))
    return false / sum(r["minutes"] for r in results)


def time_to_alarm(results, confirmed):
    """Share of drone segments confirmed at least once, and median seconds to the first confirmation."""
    n_seg, times = 0, []
    for r, conf in zip(results, confirmed):
        c = r["cands"]
        conf_w = {}
        for w, d, k in zip(c[:, 0].astype(int), c[:, 8].astype(int), conf):
            if k and d >= 0:
                conf_w.setdefault(d, set()).add(w)
        by_drone = {}
        for row in r["gt"]:
            by_drone.setdefault(int(row[1]), []).append(int(row[0]))
        for d, ws in by_drone.items():
            ws = np.unique(ws)
            for seg in np.split(ws, np.flatnonzero(np.diff(ws) > 2) + 1):    # gap of at most one window
                n_seg += 1
                hits = [w for w in conf_w.get(d, ()) if seg[0] <= w <= seg[-1]]
                if hits:
                    times.append((min(hits) - seg[0]) * HOP_S)
    return len(times) / max(n_seg, 1), float(np.median(times)) if times else float("nan"), n_seg


class Voter:
    """Wraps precomputed confirmed flags so finder_fusion.summarise counts them with its own definitions."""

    def __init__(self, flags):
        self.flags, self.i = flags, 0

    def __call__(self, c, alarm):
        f = self.flags[self.i]
        self.i += 1
        return f


def evaluate(results, scores, theta, confirmed):
    out = ff.summarise(results, scores, theta, Voter(confirmed))
    share, med, n_seg = time_to_alarm(results, confirmed)
    return {"recall_voted": out["recall_voted"], "false_per_min_voted": out["false_per_min_voted"],
            "segments_confirmed": share, "median_s_to_alarm": med, "segments": n_seg}


def calibrate(results, S, target):
    for h in GRID:
        if false_per_min(results, [x >= h for x in S]) <= target:
            return float(h)
    return float(GRID[-1])


def run_seed(seed):
    meta = json.loads((ff.GRU / f"seed_{seed}.json").read_text())
    theta = meta["threshold"]
    out = {"seed": seed, "theta": theta}
    sets = {}
    for kind in ("train_oof", "val"):
        results, packets, counts, _ = ff.load_set(kind, seed, boxes=1)
        scores = ff.split_like(results, ff.scores_of("time_gru", ff.GRU, seed, packets, counts))
        vote = [ff.any_vote(r["cands"], s > theta) for r, s in zip(results, scores)]
        spatial = [ff.spatial_vote(r["cands"], s > theta) for r, s in zip(results, scores)]
        S = [cusum(r["cands"], s, theta) for r, s in zip(results, scores)]
        sets[kind] = (results, scores, vote, spatial, S)
    tr, tr_s, tr_vote, _, tr_S = sets["train_oof"]
    target = false_per_min(tr, tr_vote)
    h_match, h_1 = calibrate(tr, tr_S, target), calibrate(tr, tr_S, 1.0)
    out.update({"train_vote_fpm": target, "h_matched": h_match, "h_1pm": h_1,
                "train_cusum_fpm_matched": false_per_min(tr, [x >= h_match for x in tr_S])})
    va, va_s, va_vote, va_spatial, va_S = sets["val"]
    out["vote_3of4"] = evaluate(va, va_s, theta, va_vote)
    out["spatial_vote"] = evaluate(va, va_s, theta, va_spatial)
    out["cusum_matched"] = evaluate(va, va_s, theta, [x >= h_match for x in va_S])
    out["cusum_1pm"] = evaluate(va, va_s, theta, [x >= h_1 for x in va_S])
    return out


def check():
    # one track moving 30 px per window, two background boxes far away
    c = np.array([[w, 100 + 30 * w, 100, 120 + 30 * w, 120, 0, 0, 0, 1] for w in range(6)]
                 + [[w, 600, 400, 620, 420, 0, 0, 0, -1] for w in (0, 3)], float)
    c = c[np.argsort(c[:, 0], kind="stable")]
    s = np.where(c[:, 8] >= 0, 1.0, 10.0)            # theta 0: the drone adds 1 per window; background boxes add 4 (clipped)
    S = cusum(c, s, 0.0)
    drone = S[c[:, 8] >= 0]
    assert np.allclose(drone, [1, 2, 3, 4, 5, 6]), drone
    bg = S[c[:, 8] < 0]
    assert np.allclose(bg, [4, 4]), bg                # window 3 is 3 windows after 0: a new track, not accumulated
    print("check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    runs = []
    for seed in SEEDS:
        r = run_seed(seed)
        runs.append(r)
        a.out.write_text(json.dumps({"runs": runs}, indent=2) + "\n")
        print(json.dumps({k: r[k] for k in ("seed", "h_matched", "h_1pm", "train_vote_fpm")}), flush=True)
        for name in ("vote_3of4", "spatial_vote", "cusum_matched", "cusum_1pm"):
            m = r[name]
            print(f"  {name:14s} recall_v {m['recall_voted']:.3f}  fpm_v {m['false_per_min_voted']:.2f}  "
                  f"segments {m['segments_confirmed']:.3f}  median {m['median_s_to_alarm']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
