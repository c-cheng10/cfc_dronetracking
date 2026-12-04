"""Sequential test (CUSUM) in place of the 3-of-4 vote: evidence adds up over windows, and the alarm fires when it
crosses a line set for a false-alarm rate.

python -m src.sequential fit --rows runs/blade/box_rows_live_train.json --out runs/sequential/live.json
python -m src.sequential score --rows runs/blade/box_rows_live_val.json --fit runs/sequential/live.json --out runs/sequential/live_val.json
python -m src.sequential clips --fit runs/sequential/live.json            # our camera's clips, window by window

The vote turns each window into fired / not fired, so a drone scoring just under the GRU's threshold for 20 windows
never alarms, and the size of a score is thrown away. Here each window gives evidence, a log-likelihood ratio:
    e = log P(window | drone) / P(window | background),
the sum of one term per input, each read from a histogram (naive Bayes: the inputs are treated as independent, which
overcounts when they agree; the line h is set empirically, which absorbs part of that):
- GRU score of the CNN's box, 20 quantile bins;
- blade FFT score inside the box (src/blade_detector.py box_score), 20 quantile bins; a box with under 100 events
  scores 0.0 and lands in the lowest bin;
- no box at all: one term, P(no box | drone window) / P(no box | window without a drone).
Each term is clipped to +-CLIP so no single window decides.

One total per track, not per view: a first version kept a single total and was worse than the vote, because once a
drone had raised it every window whose box strayed off the drone alarmed too. Now each window's box joins the track
whose last box it overlaps or whose centre lies within one box side (of the larger box) of its own; otherwise it starts
a track. That track's total becomes S = max(0, S + e) (the floor keeps a long quiet stretch from burying a drone that
appears later); every other track takes the "no box" term and is dropped at 0. The window alarms when its box's track
has S > h.

That "histogram" version lost to the vote (docs/NOTE_to_max_sequential_2026-12-03.md, Chris): the tables compress the
GRU (a confident window adds about +2.4), so h has to be about 24.5 and a drone needs about 14 windows to alarm; and a
track that didn't get the window's box took the "no box" term, so one stray box set the drone's track back.
The E18 versions (Chris, src/alarm_sequential.py) fix both:
- e18: evidence e = clip(GRU score - theta, -4, 4), theta the GRU's own threshold, so a confident window adds the full
  +4. A box joins the nearest track whose last box centre is within RADIUS_PX x lag, lag = windows since that track's
  last box (1 or 2); otherwise it starts a track. Only that track changes: S = max(0, S + e). A track with no box for
  2 windows ends. Nothing else is penalised. RADIUS_PX = 64 / 3 = 21.3 px: Chris's 64 full-resolution FRED pixels at
  our camera's angular scale (1.875 mrad), which is also the converted data's.
- e18+fft: the same, plus the box FFT's histogram term (clipped to +-4) from the histogram tables.
For each method h is the smallest value on training whose false-alarm rate is at most the vote's there.

Fitted on converted FRED single-drone training rows from src/blade_box.py (drone = the CNN's box is on a labelled
drone; background = the box is on none, or no drone is labelled), and h is the smallest value whose false-alarm rate on
those rows is at most the 3-of-4 vote's on the same rows, so validation compares recall at an equal false-alarm rate.
A false alarm is an alarmed window whose box is on no labelled drone, as for the vote. Validation is not used to fit.
The total is one per view (the pipeline gives one box per window), not one per track.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np

from src import phase1_find as finder

BINS = 20
CLIP = 4.0
SMOOTH = 1.0                    # add-one counts per bin


class Evidence:
    """Histogram log-likelihood ratios. fit() on rows; __call__(row-like) -> e."""

    def __init__(self, tables):
        self.t = tables

    @staticmethod
    def _table(pos, neg):
        edges = np.unique(np.quantile(np.concatenate([pos, neg]), np.linspace(0, 1, BINS + 1)[1:-1]))
        cp = np.bincount(np.searchsorted(edges, pos), minlength=len(edges) + 1) + SMOOTH
        cn = np.bincount(np.searchsorted(edges, neg), minlength=len(edges) + 1) + SMOOTH
        llr = np.clip(np.log(cp / cp.sum()) - np.log(cn / cn.sum()), -CLIP, CLIP)
        return {"edges": edges.tolist(), "llr": llr.tolist()}

    @classmethod
    def fit(cls, rows):
        pos = [r for r in rows if r["boxed"] and r["on_drone"]]
        neg = [r for r in rows if r["boxed"] and not r["on_any"]]
        tables = {"gru": cls._table(np.array([r["gru"] for r in pos]), np.array([r["gru"] for r in neg]))}
        fp = np.array([r["fft"] for r in pos if r["fft"] is not None])
        fn = np.array([r["fft"] for r in neg if r["fft"] is not None])
        tables["fft"] = cls._table(fp, fn)
        few_p = (sum(r["fft"] is None for r in pos) + SMOOTH) / (len(pos) + 2 * SMOOTH)
        few_n = (sum(r["fft"] is None for r in neg) + SMOOTH) / (len(neg) + 2 * SMOOTH)
        tables["fft_few"] = float(np.clip(np.log(few_p / few_n), -CLIP, CLIP))
        drone_w = [r for r in rows if r["classes"]]
        empty_w = [r for r in rows if not r["classes"]]
        nb_p = (sum(not r["boxed"] for r in drone_w) + SMOOTH) / (len(drone_w) + 2 * SMOOTH)
        nb_n = (sum(not r["boxed"] for r in empty_w) + SMOOTH) / (len(empty_w) + 2 * SMOOTH)
        tables["no_box"] = float(np.clip(np.log(nb_p / nb_n), -CLIP, CLIP))
        tables["counts"] = {"drone_boxes": len(pos), "background_boxes": len(neg), "drone_windows": len(drone_w),
                            "windows_without_drone": len(empty_w)}
        return cls(tables)

    @staticmethod
    def _look(table, v):
        return table["llr"][int(np.searchsorted(table["edges"], v))]

    def __call__(self, boxed, gru, fft):
        if not boxed:
            return self.t["no_box"]
        e = self._look(self.t["gru"], gru)
        return e + (self.t["fft_few"] if fft is None else self._look(self.t["fft"], fft))


def same_track(a, b):
    """Box a continues track box b: they overlap, or their centres are within one side of the larger box."""
    if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
        return True
    side = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) <= side


CUSUM_CLIP, RADIUS_PX, MAX_LAG = 4.0, 64.0 / 3, 2
METHODS = ("histogram", "e18", "e18+fft")


class E18:
    """Chris's E18 alarm on one stream of windows. update() once per window, in order -> (e, S of the box's track, alarm)."""

    def __init__(self, theta, h, fft_table=None):
        self.theta, self.h, self.fft_table = theta, h, fft_table
        self.tracks, self.win = [], 0                               # tracks: [last window, cx, cy, S]

    def reset(self):
        self.tracks, self.win = [], 0

    def update(self, box, gru, fft):
        self.win += 1
        self.tracks = [t for t in self.tracks if self.win - t[0] <= MAX_LAG]
        if box is None:
            return 0.0, 0.0, False
        e = float(np.clip(gru - self.theta, -CUSUM_CLIP, CUSUM_CLIP))
        if self.fft_table is not None:
            e += Evidence._look(self.fft_table, fft if fft is not None else 0.0)
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        best, best_d = None, None
        for t in self.tracks:
            lag = self.win - t[0]
            d = float(np.hypot(cx - t[1], cy - t[2]))
            if 1 <= lag and d <= RADIUS_PX * lag and (best_d is None or d < best_d):
                best, best_d = t, d
        if best is None:
            best = [self.win, cx, cy, 0.0]
            self.tracks.append(best)
        best[3] = max(0.0, best[3] + e)
        best[0], best[1], best[2] = self.win, cx, cy
        return e, best[3], best[3] >= self.h


def make_alarm(method, tables, h, theta):
    if method == "histogram":
        return Sequential(Evidence(tables), h)
    return E18(theta, h, tables["fft"] if method == "e18+fft" else None)


def alarm_from_fit(fit, theta):
    """The live demo's alarm from a fit file (theta: the running GRU's threshold)."""
    return make_alarm(fit.get("method", "histogram"), fit["tables"], fit["h"], theta)


class Sequential:
    """Per-track totals. update() once per window, in order -> (evidence, the box's track total, alarm)."""

    def __init__(self, evidence, h):
        self.evidence, self.h, self.tracks = evidence, h, []        # tracks: [box, S]


    def reset(self):
        self.tracks = []

    def update(self, box, gru, fft):
        miss = self.evidence.t["no_box"]
        e = self.evidence(box is not None, gru, fft)
        hit = None
        if box is not None:
            box = [float(v) for v in box]
            hit = next((tr for tr in self.tracks if same_track(box, tr[0])), None)
            if hit is None:
                hit = [box, 0.0]
                self.tracks.append(hit)
            hit[0], hit[1] = box, max(0.0, hit[1] + e)
        for tr in self.tracks:
            if tr is not hit:
                tr[1] = max(0.0, tr[1] + miss)
        self.tracks = [tr for tr in self.tracks if tr[1] > 0 or tr is hit]
        s = hit[1] if hit is not None else 0.0
        return e, s, s > self.h


def run(rows, method, tables, h):
    """Per row: (S of its box's track, alarmed), restarting at each recording."""
    out, last = [], None
    seq = make_alarm(method, tables, h, rows[0]["gru_threshold"] if rows else 0.0)
    for r in rows:
        if r["sequence"] != last:
            seq.reset()
            last = r["sequence"]
        _, s, alarm = seq.update(r.get("box") if r["boxed"] else None, r["gru"], r["fft"])
        out.append((s, alarm))
    return out


def vote(rows):
    out, fired, last = [], deque(maxlen=4), None
    for r in rows:
        if r["sequence"] != last:
            fired.clear()
            last = r["sequence"]
        a = r["gru"] is not None and r["gru"] > r["gru_threshold"]
        fired.append(a)
        out.append(a and sum(fired) >= 3)
    return out


def rates(rows, alarmed):
    minutes = len(rows) * finder.HOP_US / 60e6
    drone = [i for i, r in enumerate(rows) if r["classes"]]
    return {"confirmed_on_drone": round(float(np.mean([rows[i]["on_drone"] and alarmed[i] for i in drone])), 4),
            "false_alarms_per_min": round(sum(a and not r["on_any"] for r, a in zip(rows, alarmed)) / minutes, 3)}


def single(rows):
    return [r for r in rows if not r["multi_drone"]]


def fit(args):
    data = json.loads(args.rows.read_text())
    rows = single(data["rows"])
    ev = Evidence.fit(rows)
    target = rates(rows, vote(rows))["false_alarms_per_min"]
    hs = np.arange(0.0, 60.0, 0.25) if args.method == "histogram" else np.round(np.arange(0.0, 40.0001, 0.05), 2)
    h = hs[-1]
    for cand in hs:                                         # rates fall as h rises: stop at the first that matches
        if rates(rows, [a for _, a in run(rows, args.method, ev.t, cand)])["false_alarms_per_min"] <= target:
            h = cand
            break
    curve = [(h, rates(rows, [a for _, a in run(rows, args.method, ev.t, h)]))]
    result = {"method": args.method, "h": float(h), "vote_fa_per_min_train": target, "tables": ev.t, "gru": data["gru"],
              "detector": data["detector"], "train_at_h": dict(curve)[h],
              "train_vote": rates(rows, vote(rows)), "recordings": sorted({r["sequence"] for r in rows})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("h", "train_at_h", "train_vote")}, indent=1))


def score(args):
    data = json.loads(args.rows.read_text())
    f = json.loads(args.fit.read_text())
    method, tables = f.get("method", "histogram"), f["tables"]
    rows = data["rows"]
    out = {"fit": str(args.fit), "method": method, "h": f["h"]}
    for name, rs in (("all", rows), ("single_drone_recordings", single(rows))):
        seq = [a for _, a in run(rs, method, tables, f["h"])]
        out[name] = {"vote": rates(rs, vote(rs)), "sequential": rates(rs, seq)}
        grid = np.arange(0.0, 40.0, 1.0) if method == "histogram" else np.arange(0.0, 10.01, 0.5)
        out[name]["sequential_curve"] = {float(h): rates(rs, [a for _, a in run(rs, method, tables, h)]) for h in grid}
    sides = ((0, 10), (10, 20), (20, 32), (32, 64), (64, 10_000))
    seq_all, vote_all = [a for _, a in run(rows, method, tables, f["h"])], vote(rows)
    out["by_side"] = {}
    for lo, hi in sides:
        idx = [i for i, r in enumerate(rows) if r["classes"] and lo <= r["side"] < hi]
        if idx:
            out["by_side"][f"{lo}-{hi}"] = {"drone_windows": len(idx),
                                            "vote": round(float(np.mean([rows[i]["on_drone"] and vote_all[i] for i in idx])), 4),
                                            "sequential": round(float(np.mean([rows[i]["on_drone"] and seq_all[i] for i in idx])), 4)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("h", "by_side")} | {n: {k: v for k, v in out[n].items() if k != "sequential_curve"}
                                                              for n in ("all", "single_drone_recordings")}, indent=1))


def clips(args):
    """Our camera's clips through the live pipeline (the fit's CNN and GRU) and the box FFT, with S per window."""
    from src.blade_detector import BladeDetector
    from src.live_demo import DETECTOR, GRU, Pipeline
    f = json.loads(args.fit.read_text())
    gru = Path(f["gru"]) if f["gru"] != "None" else GRU
    det_dir = Path(f["detector"]) if f["detector"] != "None" else DETECTOR
    pipe, blade = Pipeline("cnn", 640, 480, False, 1, None, gru, det_dir), BladeDetector(640, 480)
    seq = alarm_from_fit(f, pipe.threshold)
    for clip in sorted(Path("experiments/silkyev/clips").glob("*.npz")):
        d = np.load(clip)
        x, y, t, p = (d["x"].astype(np.int32), d["y"].astype(np.int32), d["t"].astype(np.int64), d["p"].astype(np.float32))
        seq.reset()
        line = []
        for w0 in range(0, int(t[-1]) - finder.WIN_US + 2, finder.HOP_US):
            a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
            box, _, score = pipe.window(x[a:b], y[a:b], t[a:b], p[a:b], w0)
            fft = blade.box_score(x[a:b], y[a:b], t[a:b], w0, box)[0] if box is not None else None   # 0.0 if few
            e, s, alarm = seq.update(box, score, fft)
            line.append(f"{e:+.1f}>{s:.1f}{'!' if alarm else ''}")
        print(f"{clip.stem:24s} h={seq.h:.1f}  " + " ".join(line))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("fit", "score", "clips"))
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--method", choices=METHODS, default="e18", help="fit: which alarm")
    args = ap.parse_args()
    if args.command == "fit" and (args.rows is None or args.out is None):
        ap.error("fit needs --rows and --out")
    if args.command == "score" and (args.rows is None or args.fit is None or args.out is None):
        ap.error("score needs --rows, --fit and --out")
    if args.command == "clips" and args.fit is None:
        ap.error("clips needs --fit")
    {"fit": fit, "score": score, "clips": clips}[args.command](args)


if __name__ == "__main__":
    main()
