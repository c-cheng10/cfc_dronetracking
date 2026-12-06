"""Does the live demo's drawn box keep up with a moving drone? Display only: the alarms themselves are unchanged.

python -m src.eval_box_lag --raw runs/live/20261205-161704.raw --labels experiments/labels/20261205-161704_coordinates.txt --until 782.9 --out runs/box-lag/dec5.json
python -m src.eval_box_lag --raw runs/live/20261206-143551.raw --out runs/box-lag/dec6.json      # unlabelled: continuity only

Replays the live demo's Pipeline over every window in order (CNN on the GPU), the 3-of-4 vote and the Tracker, each
alarm reaching the tracker --delay-ms after its window ends (live: 36 ms mean, 82 ms p95 on December 6). Displays:
  before   rule handoff given the scored box, the best of the window's 3 CNN frames (the live demo until December 6)
  handoff  rule handoff given the newest frame's box and that frame's time (live_demo Pipeline.display)
  fast     rule fast, the same
With labels, at each 33.3 ms step against the label within half a step, by the label's speed (px/s): on-drone (box
centre inside the label grown by 25 px), IoU, centre error, and lag along the motion (ms; + = behind); and off-drone,
seconds per minute of boxes away from any label up to --until (after it: the landed drone). Always: tracks started
per voted alarm, and how far each alarm moved an existing track's box back against its motion.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src import phase1_find as finder
from src.event_kernels import NoiseFilter, warm_up
from src.evt3 import read_evt3
from src.live_demo import DENOISE_US, DETECTOR, Pipeline
from src.tracker import FAST_STEP_US, GROW_PX, STEP_US, Tracker

W, H = 640, 480
BINS = ((0, 50), (50, 150), (150, 400), (400, 1e9))
DISPLAYS = {"before": ("handoff", False), "handoff": ("handoff", True), "fast": ("fast", True)}


def load_labels(path):
    rows = []
    for line in open(path):
        ts, rest = line.split(":", 1)
        rows.append([float(ts) * 1e6, *[float(s) for s in rest.split(",")[:4]]])
    return np.array(rows).reshape(-1, 5)                                 # t_us, x1, y1, x2, y2


def windows(pipe, x, y, p, t):
    """Per window (end, scored box, score, newest-frame box, its time); then the voted ones."""
    out, fired, voted = [], [], []
    for w_end in range(finder.WIN_US, int(t[-1]) + 1, finder.HOP_US):
        i0, i1 = np.searchsorted(t, [w_end - finder.WIN_US, w_end])
        box, _, score = pipe.window(x[i0:i1], y[i0:i1], t[i0:i1], p[i0:i1], w_end - finder.WIN_US)
        show = pipe.display or (box, None)
        a = score is not None and score > pipe.threshold
        fired = (fired + [a])[-4:]
        if a and sum(fired) >= 3:
            voted.append((w_end, box, score, *show))
        out.append(a)
    return voted, int(np.sum(out))


def replay(display, voted, x, y, t, kept, delay_us):
    """Shown boxes on the 33.3 ms grid, tracks started, and per alarm on an existing moving track its pull-back (px)."""
    rule, newest = DISPLAYS[display]
    tr, step = Tracker(rule), FAST_STEP_US if rule == "fast" else STEP_US
    grid, shown, started, pullback, ai, gi = np.arange(STEP_US, int(t[-1]) + 1, STEP_US), [], 0, [], 0, 0
    ids = set()
    for s in range(step, int(t[-1]) + 1, step):
        while ai < len(voted) and voted[ai][0] + delay_us <= s:
            w_end, box, score, show_box, show_t = voted[ai]
            before = {k.id: (k.centre.copy(), k.velocity.copy()) for k in tr.tracks}
            k = tr.alarm(w_end, show_box if newest else box, score, show_t if newest else None)
            if k.id not in ids:
                ids.add(k.id)
                started += 1
            elif k.id in before and np.hypot(*before[k.id][1]) > 50:
                c0, v = before[k.id]
                pullback.append(float(-np.dot(k.centre - c0, v) / np.hypot(*v)))
            ai += 1
        i0, i1 = np.searchsorted(t, [s - STEP_US, s])
        m = kept[i0:i1]
        boxes = np.array([k.box for k in tr.step(s, x[i0:i1][m], y[i0:i1][m])]).reshape(-1, 4)
        while gi < len(grid) and grid[gi] < s + step:
            shown.append(boxes)
            gi += 1
    shown += [np.zeros((0, 4))] * (len(grid) - len(shown))
    return grid, shown, started, pullback


def score_labels(grid, shown, labels, until_us):
    lt, lc = labels[:, 0], (labels[:, 1:3] + labels[:, 3:5]) / 2
    vel = np.full((len(labels), 2), np.nan)
    for i in range(2, len(labels) - 2):
        if lt[i + 2] - lt[i - 2] < 4.5 * 33_334:                      # contiguous frames only
            vel[i] = (lc[i + 2] - lc[i - 2]) / ((lt[i + 2] - lt[i - 2]) / 1e6)
    speed = np.hypot(*vel.T)
    rows, off_us, span_us = [], 0, 0
    for g, boxes in zip(grid, shown):
        if g > until_us:
            break
        span_us += STEP_US
        j = int(np.searchsorted(lt, g))
        j = min((q for q in (j - 1, j) if 0 <= q < len(lt)), key=lambda q: abs(lt[q] - g), default=None)
        lab = j if j is not None and abs(lt[j] - g) <= STEP_US / 2 else None
        c = (boxes[:, :2] + boxes[:, 2:]) / 2
        if lab is None:
            off_us += STEP_US * len(boxes)
            continue
        gb = labels[lab, 1:]
        grown_in = (c[:, 0] >= gb[0] - GROW_PX) & (c[:, 0] <= gb[2] + GROW_PX) & (c[:, 1] >= gb[1] - GROW_PX) & (c[:, 1] <= gb[3] + GROW_PX)
        off_us += STEP_US * int((~grown_in).sum())
        row = {"speed": speed[lab], "on": bool(grown_in.any()), "err": np.nan, "lag": np.nan, "iou": 0.0}
        if len(boxes):
            d = np.hypot(*(c - lc[lab]).T)
            b = boxes[int(np.argmin(d))]
            row["err"] = float(d.min())
            if speed[lab] > 50:
                row["lag"] = float(-np.dot(c[int(np.argmin(d))] - lc[lab], vel[lab]) / speed[lab] ** 2 * 1e3)
            iw, ih = max(0, min(b[2], gb[2]) - max(b[0], gb[0])), max(0, min(b[3], gb[3]) - max(b[1], gb[1]))
            row["iou"] = iw * ih / ((b[2] - b[0]) * (b[3] - b[1]) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - iw * ih)
        rows.append(row)
    out = {"off_drone_s_per_min": round(off_us / span_us * 60, 2)}
    for lo, hi in BINS:
        r = [q for q in rows if lo <= q["speed"] < hi]
        err = [q["err"] for q in r if not np.isnan(q["err"])]
        lag = [q["lag"] for q in r if not np.isnan(q["lag"])]
        out[f"{lo:g}-{hi:g} px/s"] = {"frames": len(r), "on_drone": round(float(np.mean([q["on"] for q in r])), 3) if r else None,
                                      "iou": round(float(np.mean([q["iou"] for q in r])), 3) if r else None,
                                      "centre_err_px": round(float(np.median(err)), 1) if err else None,
                                      "lag_ms": round(float(np.median(lag)), 0) if lag else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--labels", type=Path, help="label tool export (<stamp>_coordinates.txt)")
    ap.add_argument("--until", type=float, help="score off-drone only up to this many seconds")
    ap.add_argument("--gru", default="runs/silky-t1/ours-gru")
    ap.add_argument("--detector", default="runs/silky-t1/thin-detector")
    ap.add_argument("--delay-ms", type=float, default=40)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    x, y, p, t = read_evt3(args.raw)
    x, y, p, t = x.astype(np.int32), y.astype(np.int32), p.astype(np.float32), t.astype(np.int64)
    warm_up()
    nf, kept = NoiseFilter(W, H, DENOISE_US), np.empty(len(t), bool)
    edges = np.searchsorted(t, np.arange(0, int(t[-1]) + 5_000, 5_000))
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            kept[a:b] = nf(x[a:b], y[a:b], t[a:b])
    pipe = Pipeline("cnn", W, H, False, 1, None, args.gru, args.detector or DETECTOR, "cuda")
    voted, over = windows(pipe, x, y, p, t)
    print(f"{args.raw.name}: {len(t):,} events, {t[-1] / 1e6:.1f} s; {over} windows over threshold, {len(voted)} voted alarms",
          flush=True)
    labels = load_labels(args.labels) if args.labels else None
    report = {"raw": str(args.raw), "labels": str(args.labels), "gru": args.gru, "detector": args.detector,
              "threshold": pipe.threshold, "delay_ms": args.delay_ms, "voted_alarms": len(voted),
              "newest_frame_box_age_ms": None, "displays": {}}
    ages = [(w_end - st) / 1e3 for w_end, _, _, _, st in voted if st is not None]
    report["newest_frame_box_age_ms"] = {"median": float(np.median(ages)), "max": float(np.max(ages))} if ages else None
    for display in DISPLAYS:
        grid, shown, started, pullback = replay(display, voted, x, y, t, kept, args.delay_ms * 1000)
        res = {"tracks_started": started, "alarms_on_a_moving_track": len(pullback),
               "pullback_px": None if not pullback else {"median": round(float(np.median(pullback)), 1),
                                                         "p90": round(float(np.percentile(pullback, 90)), 1),
                                                         "max": round(float(np.max(pullback)), 1)}}
        if labels is not None:
            res |= score_labels(grid, shown, labels, (args.until or np.inf) * 1e6)
        report["displays"][display] = res
        print(display, json.dumps(res), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
