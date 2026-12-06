"""Display tracker for the live demo (spec: docs/HANDOFF_from_chris_2026-11-28.md). It never raises an alarm.

    from src.tracker import Tracker, bearing
    tr = Tracker()
    tr.alarm(t_us, box, score)       # each voted GRU alarm, every 0.25 s
    tracks = tr.step(t_us, x, y)     # at ~30 Hz, with the events of the last 33 ms
    for k in tracks: k.box, k.trail, k.coasting, k.id, bearing(*k.centre, ...)

- An alarm updates the nearest track whose centre is within LINK_PX of the alarm box's centre, or starts a new track.
  Given the time the box shows (box_t_us; the live demo passes the CNN frame's end), the track's centre at that time is
  used, and a track that was on the box keeps its own newer centre instead of jumping back to it (a fast drone).
- Each step moves a track to the centroid of the events inside its box grown by GROW_PX (box size kept),
  through an alpha-beta filter, which predicts where to look next.
- A track is coasting when its last alarm is more than one 0.25 s window old, and dropped after
  ALARM_TIMEOUT_S without an alarm.
- Fewer than MIN_EVENTS in its box: rule "handoff" drops it; rule "hold" moves it on its velocity and drops it
  after HOLD_S without enough events.
- Rule "fast" (plan E15, docs/PLAN_demo_boxing_2026-11-30.md) is "handoff" plus: snap a new or displaced track onto
  the last 33 ms of events in the alarm box instead of keeping the 0.5 s swept box; step every FAST_STEP_US; median
  centre; size from the events' spread (clamped to [MIN_SIDE_PX, last alarm box]); gates that widen with speed.

python -m src.tracker --check     # offline check on the Phase 3 validation recordings (plan E8)
"""

import argparse
import json
from collections import deque
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

import numpy as np

LINK_PX = 50
GROW_PX = 25
STEP_US = 33_333
MIN_EVENTS = 5
ALARM_TIMEOUT_S = 1.0
HOLD_S = 1.0
TRAIL_S = 2.0
ALPHA, BETA = 0.5, 0.1
COAST_AFTER_US = 300_000       # one 0.25 s window plus slack
FAST_STEP_US = 11_111          # rule "fast": 3 steps per 33 ms frame, each on the last STEP_US of events
MIN_SIDE_PX = 6
SIZE_KEEP = 0.7
SPREAD_Q = 80                  # half-size = q80(|event - median|) / 0.8, exact for a uniform blob
SIZE_GAIN = np.array([1.829, 3.696])   # labelled side / event-spread side, per axis: plan E15b, runs/tracker-size-gain.json (22 training recordings)


@dataclass
class Track:
    id: int
    centre: np.ndarray            # x, y in pixels
    size: np.ndarray              # width, height
    t_us: int
    last_alarm_us: int
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    last_seen_us: int = 0
    trail: deque = field(default_factory=deque)
    coasting: bool = False
    max_size: np.ndarray = None   # rule "fast": the last alarm box's size caps the event-based size
    snap: bool = False            # rule "fast": re-centre and re-size on the alarm box's events at the next step
    raw_spread: np.ndarray = None # rule "fast": the last event-spread size before gain and clamp (for --calibrate)

    @property
    def box(self):
        return np.concatenate([self.centre - self.size / 2, self.centre + self.size / 2])

    def position_at(self, t_us):
        """The centre at t_us, interpolated along the trail (the current centre from t_us on or with no trail)."""
        if not self.trail or t_us >= max(e[0] for e in self.trail):
            return self.centre.copy()
        tr = np.array(sorted(self.trail, key=lambda e: e[0]), float)
        return np.array([np.interp(t_us, tr[:, 0], tr[:, 1]), np.interp(t_us, tr[:, 0], tr[:, 2])])


def centre_size(box):
    box = np.asarray(box, float)
    return (box[:2] + box[2:]) / 2, box[2:] - box[:2]


class Tracker:
    def __init__(self, rule="handoff", alarm_timeout_s=ALARM_TIMEOUT_S):
        if rule not in ("handoff", "hold", "fast"):
            raise ValueError(rule)
        self.rule, self.alarm_timeout_us = rule, None if alarm_timeout_s is None else alarm_timeout_s * 1e6
        self.tracks, self._ids = [], count(1)

    def alarm(self, t_us, box, score, box_t_us=None):
        """A voted alarm. Returns the track it updated or started.

        box_t_us: the time the box shows (its frame's end), when known. A track is then linked and checked against where
        it was at that time, not where it is now, and one that was on the box keeps its own, newer centre: the alarm
        refreshes it instead of pulling it back to where a fast drone was when the frame ended. Without box_t_us, as
        before: rule "handoff" takes the alarm box, rule "fast" snaps when its centre is outside it."""
        c, s = centre_size(box)
        fast, timed = self.rule == "fast", box_t_us is not None
        ref = lambda k: k.position_at(box_t_us) if timed else k.centre
        reach = lambda k: LINK_PX + (np.hypot(*k.velocity) * 0.25 if fast else 0)
        near = [k for k in self.tracks if np.hypot(*(ref(k) - c)) <= reach(k)]
        moved = True
        if near:
            k = min(near, key=lambda k: np.hypot(*(ref(k) - c)))
            k.last_alarm_us, k.score, k.coasting = t_us, score, False
            on_box = np.all(np.abs(ref(k) - c) <= s / 2 + (GROW_PX if timed else 0))
            if timed and on_box:                      # following the drone: keep the centre (and velocity)
                moved = False
                if fast:
                    k.max_size = s
                else:
                    k.size = s
            elif not fast:
                k.centre, k.size = c, s
            else:
                k.max_size, k.snap = s, k.snap or not on_box
        else:
            k = Track(next(self._ids), c, s, t_us, t_us, score, last_seen_us=t_us, max_size=s, snap=fast)
            self.tracks.append(k)
        if k.snap:                                    # search the whole alarm box at the next step
            k.centre, k.size, k.velocity, moved = c, s, np.zeros(2), True
        if moved:
            k.trail.append((t_us, *k.centre))
        return k

    def step(self, t_us, x, y):
        """Update every track with the events (x, y) of the last ~33 ms. Returns the live tracks."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        alive = []
        for k in self.tracks:
            dt = max(t_us - k.t_us, 1) / 1e6
            predicted = k.centre + k.velocity * dt
            grow = GROW_PX + (0.5 * np.hypot(*k.velocity) * dt if self.rule == "fast" else 0)
            lo, hi = predicted - k.size / 2 - grow, predicted + k.size / 2 + grow
            inside = (x >= lo[0]) & (x < hi[0]) & (y >= lo[1]) & (y < hi[1])
            if inside.sum() >= MIN_EVENTS and self.rule == "fast":
                xs, ys = x[inside], y[inside]
                med = np.array([np.median(xs), np.median(ys)])
                spread = np.array([np.percentile(np.abs(xs - med[0]), SPREAD_Q),
                                   np.percentile(np.abs(ys - med[1]), SPREAD_Q)]) * 2 / (SPREAD_Q / 100)
                k.raw_spread = spread
                spread = np.clip(spread * SIZE_GAIN, MIN_SIDE_PX, np.maximum(k.max_size, MIN_SIDE_PX))
                if k.snap:
                    k.centre, k.size, k.velocity, k.snap = med, spread, np.zeros(2), False
                else:
                    residual = med - predicted
                    k.centre = predicted + ALPHA * residual
                    k.velocity = k.velocity + BETA * residual / dt
                    k.size = SIZE_KEEP * k.size + (1 - SIZE_KEEP) * spread
                k.last_seen_us = t_us
            elif inside.sum() >= MIN_EVENTS:
                residual = np.array([x[inside].mean(), y[inside].mean()]) - predicted
                k.centre = predicted + ALPHA * residual
                k.velocity = k.velocity + BETA * residual / dt
                k.last_seen_us = t_us
            elif self.rule == "handoff":
                continue
            else:
                k.centre = predicted
                if t_us - k.last_seen_us > HOLD_S * 1e6:
                    continue
            if self.alarm_timeout_us is not None and t_us - k.last_alarm_us > self.alarm_timeout_us:
                continue
            k.t_us = t_us
            k.coasting = t_us - k.last_alarm_us > COAST_AFTER_US
            k.trail.append((t_us, *k.centre))
            while k.trail and k.trail[0][0] < t_us - TRAIL_S * 1e6:
                k.trail.popleft()
            alive.append(k)
        self.tracks = alive
        return alive


def bearing(cx, cy, width, height, focal_mm, pitch_mm=0.015):
    """(azimuth, elevation) in degrees from the optical axis; positive is right and up. pitch_mm is per pixel."""
    return (float(np.degrees(np.arctan((cx - width / 2) * pitch_mm / focal_mm))),
            float(np.degrees(np.arctan((height / 2 - cy) * pitch_mm / focal_mm))))


def _self_check():
    tr = Tracker()
    rng = np.random.default_rng(0)
    tr.alarm(0, (100, 100, 120, 120), 1.0)
    for i in range(1, 31):                           # a 20 px blob moving right at 300 px/s
        t = i * STEP_US
        cx = 110 + 300 * t / 1e6
        tracks = tr.step(t, rng.uniform(cx - 10, cx + 10, 40), rng.uniform(100, 120, 40))
    assert len(tracks) == 1 and abs(tracks[0].centre[0] - (110 + 300 * 30 * STEP_US / 1e6)) < 8, tracks[0].centre
    assert tracks[0].coasting and not tr.step(31 * STEP_US, [], []), "handoff rule drops an empty box"
    assert tr.alarm(0, (0, 0, 10, 10), 1).id != tr.alarm(0, (500, 500, 510, 510), 1).id
    assert bearing(640, 360, 1280, 720, 8) == (0.0, 0.0)
    # rule "fast": a 20 px blob at 1500 px/s; the alarm box is its 0.5 s swept path, ending at t = 0.5 s
    fast, speed = Tracker("fast"), 1500
    blob = lambda t: (rng.uniform(100 + speed * t / 1e6 - 10, 100 + speed * t / 1e6 + 10, 60), rng.uniform(300, 320, 60))
    fast.alarm(500_000, (90, 300, 100 + speed * 0.5 + 10, 320), 1.0)
    for i in range(1, 91):                           # 1 s at FAST_STEP_US
        t = 500_000 + i * FAST_STEP_US
        tracks = fast.step(t, *blob(t))
    true_x = 100 + speed * t / 1e6
    assert len(tracks) == 1 and abs(tracks[0].centre[0] - true_x) < 15, (tracks[0].centre, true_x)
    expect = np.minimum(20 * SIZE_GAIN, [speed * 0.5 + 20, 20])          # gained, clamped to the alarm box
    assert np.all(np.abs(tracks[0].size - expect) < 0.4 * expect), (tracks[0].size, expect)   # not the 770 px swept box
    # a late alarm (its box shows the drone 150 ms ago) must not pull a followed track back, given the box's time
    for rule, speed, step in (("handoff", 300, STEP_US), ("fast", 1500, FAST_STEP_US)):
        errors = {}
        for timed in (False, True):
            trk, pos = Tracker(rule), lambda t: 100 + speed * t / 1e6
            trk.alarm(0, (pos(0) - 10, 300, pos(0) + 10, 320), 1.0, 0 if timed else None)
            errors[timed] = []
            for i in range(1, 1_000_000 // step + 1):
                t = i * step
                smear = pos(t - rng.uniform(0, STEP_US, 60))             # the last 33 ms of a 20 px drone's events
                trk.step(t, smear + rng.uniform(-10, 10, 60), rng.uniform(300, 320, 60))
                if t % 250_000 < step:                                   # an alarm every 0.25 s, its box 150 ms old
                    shown = pos(t - 150_000)
                    k = trk.alarm(t, (shown - 10, 300, shown + 10, 320), 1.0, t - 150_000 if timed else None)
                    errors[timed].append(abs(k.centre[0] - pos(t - STEP_US / 2)))
        assert max(errors[True]) < 15 and min(errors[False]) > 0.1 * speed * 0.8, (rule, errors)


def check(out):
    """Plan E8: follow each validation recording's longest track on events alone."""
    from src import finder_cnn
    from src import phase1_find as finder
    from src.data.cnn_windows import load_splits
    report = {}
    for name in load_splits("phase3")[1]:
        tracks = finder.load_tracks(name)
        gt = max(tracks.values(), key=lambda g: g["t"][-1] - g["t"][0])
        x, y, t, _ = finder_cnn.load_events(name)
        hot = finder.hot_pixel_mask(x, y, t, json.loads((finder.OUT / "phase1_find_params.json").read_text())["hot_frac"])
        cold = ~hot[y * finder.WIDTH + x]
        x, y, t = x[cold], y[cold], t[cold]
        row = {"class": gt["cls"], "track_s": float((gt["t"][-1] - gt["t"][0]) / 1e6)}
        for rule in ("handoff", "hold"):
            tr = Tracker(rule, alarm_timeout_s=None)
            tr.alarm(int(gt["t"][0]), gt["box"][0], 1.0)
            errors, inside, followed_until = [], [], gt["t"][0]
            for now in range(int(gt["t"][0]) + STEP_US, int(gt["t"][-1]) + 1, STEP_US):
                i0, i1 = np.searchsorted(t, [now - STEP_US, now])
                live = tr.step(now, x[i0:i1], y[i0:i1])
                if not live:
                    break
                followed_until = now
                j = np.searchsorted(gt["t"], now)
                if j < len(gt["t"]) and abs(gt["t"][j] - now) <= STEP_US // 2:
                    b = gt["box"][j]
                    c = live[0].centre
                    errors.append(float(np.hypot(*(c - (b[:2] + b[2:]) / 2))))
                    inside.append(bool(b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3]))
            row[rule] = {"followed_share": float((followed_until - gt["t"][0]) / max(gt["t"][-1] - gt["t"][0], 1)),
                         "median_error_px": float(np.median(errors)) if errors else None,
                         "inside_share": float(np.mean(inside)) if inside else None, "frames": len(errors)}
        report[name] = row
        print(name, json.dumps(row), flush=True)
    for rule in ("handoff", "hold"):
        rows = [r[rule] for r in report.values()]
        print(f"{rule}: followed {np.mean([r['followed_share'] for r in rows]):.3f} of track length (median "
              f"{np.median([r['followed_share'] for r in rows]):.3f}), median error "
              f"{np.median([r['median_error_px'] for r in rows if r['median_error_px'] is not None]):.1f} px, "
              f"inside {np.mean([r['inside_share'] for r in rows if r['inside_share'] is not None]):.3f}")
    out.write_text(json.dumps(report, indent=1) + "\n")


def calibrate(out):
    """Plan E15b: SIZE_GAIN from the Phase 3 *training* recordings (labelled side / raw event-spread side)."""
    from src import finder_cnn
    from src import phase1_find as finder
    from src.data.cnn_windows import load_splits
    hot_frac = json.loads((finder.OUT / "phase1_find_params.json").read_text())["hot_frac"]
    per_rec = {}
    for name in load_splits("phase3")[0]:
        gt = max(finder.load_tracks(name).values(), key=lambda g: g["t"][-1] - g["t"][0])
        x, y, t, _ = finder_cnn.load_events(name)
        cold = ~finder.hot_pixel_mask(x, y, t, hot_frac)[y * finder.WIDTH + x]
        x, y, t = x[cold], y[cold], t[cold]
        tr = Tracker("fast", alarm_timeout_s=None)
        tr.alarm(int(gt["t"][0]), gt["box"][0], 1.0)
        ratios = []
        for now in range(int(gt["t"][0]) + FAST_STEP_US, int(gt["t"][-1]) + 1, FAST_STEP_US):
            i0, i1 = np.searchsorted(t, [now - STEP_US, now])
            live = tr.step(now, x[i0:i1], y[i0:i1])
            if not live:
                break
            j = np.searchsorted(gt["t"], now)
            k = live[0]
            if j < len(gt["t"]) and abs(int(gt["t"][j]) - now) <= FAST_STEP_US // 2 and k.raw_spread is not None:
                b = np.asarray(gt["box"][j], float)
                if b[0] <= k.centre[0] <= b[2] and b[1] <= k.centre[1] <= b[3]:
                    ratios.append((b[2:] - b[:2]) / k.raw_spread)
        if ratios:
            per_rec[name] = {"cls": gt["cls"], "n": len(ratios), "ratio": np.median(ratios, axis=0).tolist()}
            print(name, per_rec[name], flush=True)
    gain = np.median([r["ratio"] for r in per_rec.values()], axis=0)
    print(f"SIZE_GAIN = {gain.round(3).tolist()} from {len(per_rec)} training recordings")
    out.write_text(json.dumps({"size_gain": gain.tolist(), "recordings": per_rec}, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, metavar="OUT", help="run the offline check and write OUT")
    parser.add_argument("--calibrate", type=Path, metavar="OUT", help="plan E15b: size gain on training recordings")
    args = parser.parse_args()
    _self_check()
    if args.check:
        check(args.check)
    if args.calibrate:
        calibrate(args.calibrate)
