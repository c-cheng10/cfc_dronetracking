"""Display tracker for the live demo (spec: docs/HANDOFF_from_chris_2026-11-28.md). It never raises an alarm.

    from src.tracker import Tracker, bearing
    tr = Tracker()
    tr.alarm(t_us, box, score)       # each voted GRU alarm, every 0.25 s
    tracks = tr.step(t_us, x, y)     # at ~30 Hz, with the events of the last 33 ms
    for k in tracks: k.box, k.trail, k.coasting, k.id, bearing(*k.centre, ...)

- An alarm updates the nearest track whose centre is within LINK_PX of the alarm box's centre, or starts a new track.
- Each step moves a track to the centroid of the events inside its box grown by GROW_PX (box size kept),
  through an alpha-beta filter, which predicts where to look next.
- A track is coasting when its last alarm is more than one 0.25 s window old, and dropped after
  ALARM_TIMEOUT_S without an alarm.
- Fewer than MIN_EVENTS in its box: rule "handoff" drops it; rule "hold" moves it on its velocity and drops it
  after HOLD_S without enough events.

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

    @property
    def box(self):
        return np.concatenate([self.centre - self.size / 2, self.centre + self.size / 2])


def centre_size(box):
    box = np.asarray(box, float)
    return (box[:2] + box[2:]) / 2, box[2:] - box[:2]


class Tracker:
    def __init__(self, rule="handoff", alarm_timeout_s=ALARM_TIMEOUT_S):
        if rule not in ("handoff", "hold"):
            raise ValueError(rule)
        self.rule, self.alarm_timeout_us = rule, None if alarm_timeout_s is None else alarm_timeout_s * 1e6
        self.tracks, self._ids = [], count(1)

    def alarm(self, t_us, box, score):
        """A voted alarm. Returns the track it updated or started."""
        c, s = centre_size(box)
        near = [k for k in self.tracks if np.hypot(*(k.centre - c)) <= LINK_PX]
        if near:
            k = min(near, key=lambda k: np.hypot(*(k.centre - c)))
            k.centre, k.size, k.last_alarm_us, k.score, k.coasting = c, s, t_us, score, False
        else:
            k = Track(next(self._ids), c, s, t_us, t_us, score, last_seen_us=t_us)
            self.tracks.append(k)
        k.trail.append((t_us, *c))
        return k

    def step(self, t_us, x, y):
        """Update every track with the events (x, y) of the last ~33 ms. Returns the live tracks."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        alive = []
        for k in self.tracks:
            dt = max(t_us - k.t_us, 1) / 1e6
            predicted = k.centre + k.velocity * dt
            lo, hi = predicted - k.size / 2 - GROW_PX, predicted + k.size / 2 + GROW_PX
            inside = (x >= lo[0]) & (x < hi[0]) & (y >= lo[1]) & (y < hi[1])
            if inside.sum() >= MIN_EVENTS:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", type=Path, metavar="OUT", help="run the offline check and write OUT")
    args = parser.parse_args()
    _self_check()
    if args.check:
        check(args.check)
