"""Plan E17: display tracker driven by the CNN's per-frame detections (docs/HANDOFF_tracker_redesign_2026-11-30.md,
pre-registered in docs/PLAN_tracker_redesign.md). Display only: it never raises an alarm.

    from src.tracker_detect import DetectDisplay
    disp = DetectDisplay()
    disp.alarm(t_us, box, score)             # each voted alarm (window end time), as for src.tracker.Tracker
    disp.frame(t_us, probs, boxes)           # every 33,333 us: the detector's peaks (prob >= 0.1, full-res boxes)
    disp.fast_step(t_us, x, y)               # every 11,111 us: events of the last 33 ms, for the fallback tracker
    for d in disp.shown(t_us): d.box, d.id, d.coasting

- DetectTracker: a constant-velocity Kalman filter on [cx, cy, vx, vy, w, h] per track, ByteTrack-style two-stage
  greedy matching (high detections to every track, then low detections to the tracks left), births from unmatched
  high detections with probability >= BIRTH_PROB, tentative -> active after CONFIRM_HITS matches within
  CONFIRM_FRAMES frames, deletion after MAX_COAST_FRAMES frames without a match.
- DetectDisplay links each voted alarm to the active or tentative track whose predicted centre lies inside the alarm
  box grown by LINK_GROW_PX (nearest to the alarm box's centre). With no such track the alarm goes to a fallback
  src.tracker.Tracker("fast"), so a detector miss is never worse than E15b. A detection track is shown solid while
  its last linked alarm is under COAST_AFTER_US old, dashed (coasting) up to ALARM_TIMEOUT_US, then hidden.
  Nothing is ever shown without a voted alarm in the last second.

python -m src.tracker_detect              # assert-based self-checks
"""

from dataclasses import dataclass, field
from itertools import count

import numpy as np

from src.tracker import FAST_STEP_US, Tracker, centre_size

FRAME_STEP_US = 33_333
DT = FRAME_STEP_US / 1e6
ACCEL_STD = 1_500.0            # px/s^2, process noise on position and velocity
SIZE_WALK_PX = 2.0             # random walk per frame on w and h
MEAS_CENTRE_PX = 2.0
MEAS_SIZE_PX = 4.0
INIT_VEL_STD = 600.0           # px/s. The handoff fixed 300; with 300 a new track's gate on its 2nd frame is ~41 px, so a
                               # 1,500 px/s target (50 px per frame) can never be matched and the handoff's own self-check
                               # fails. 600 gives a ~70 px gate. Changed before any scoring; see docs/PLAN_tracker_redesign.md.
HIGH_PROB = 0.5                # high detections; low ones are MIN_PROB (0.1) to HIGH_PROB
BIRTH_PROB = 0.6
GATE_BASE_PX = 10.0
GATE_SIGMAS = 3.0
CONFIRM_HITS, CONFIRM_FRAMES = 3, 5
MAX_COAST_FRAMES = 15          # 0.5 s
LINK_GROW_PX = 25
COAST_AFTER_US = 300_000
ALARM_TIMEOUT_US = 1_000_000
FALLBACK_ID_OFFSET = 1_000_000  # fallback ("fast") track ids are shown as offset + their own id
TRAIL_US = 2_000_000           # display only

F = np.eye(6)
F[0, 2] = F[1, 3] = DT
H = np.zeros((4, 6))
H[0, 0] = H[1, 1] = H[2, 4] = H[3, 5] = 1.0
_q = ACCEL_STD ** 2 * np.array([[DT ** 4 / 4, DT ** 3 / 2], [DT ** 3 / 2, DT ** 2]])
Q = np.zeros((6, 6))
for _p, _v in ((0, 2), (1, 3)):
    Q[np.ix_([_p, _v], [_p, _v])] = _q
Q[4, 4] = Q[5, 5] = SIZE_WALK_PX ** 2
R = np.diag([MEAS_CENTRE_PX ** 2] * 2 + [MEAS_SIZE_PX ** 2] * 2)
P0 = np.diag([MEAS_CENTRE_PX ** 2] * 2 + [INIT_VEL_STD ** 2] * 2 + [MEAS_SIZE_PX ** 2] * 2)


def to_cxcywh(box):
    c, s = centre_size(box)
    return np.array([c[0], c[1], s[0], s[1]])


@dataclass
class KTrack:
    id: int
    x: np.ndarray                 # [cx, cy, vx, vy, w, h]
    P: np.ndarray
    born: int                     # frame index of birth
    hits: int = 1
    misses: int = 0               # consecutive frames without a match
    active: bool = False
    last_alarm_us: int = None     # the last voted alarm linked to this track
    score: float = None           # that alarm's GRU logit (display only)
    trail: list = field(default_factory=list)   # (t_us, cx, cy) over the last TRAIL_US (display only)

    @property
    def centre(self):
        return self.x[:2].copy()

    @property
    def box(self):
        c, s = self.x[:2], np.maximum(self.x[4:6], 1.0)
        return np.concatenate([c - s / 2, c + s / 2])

    def gate(self):
        return GATE_BASE_PX + GATE_SIGMAS * np.sqrt(max(self.P[0, 0], self.P[1, 1]))


class DetectTracker:
    """Kalman + ByteTrack-style association on per-frame detections. Call step() once per frame, in order."""

    def __init__(self):
        self.tracks, self._ids, self.frame_index, self.t_us = [], count(1), 0, None

    def predicted_centre(self, k, t_us):
        """The track's centre extrapolated to t_us from its last frame (for alarm linking between frames)."""
        dt = 0.0 if self.t_us is None else (t_us - self.t_us) / 1e6
        return k.x[:2] + k.x[2:4] * dt

    def _match(self, tracks, dets):
        """Greedy by ascending distance / gate. Returns [(track, det index)], unmatched tracks, unmatched det indices."""
        pairs = []
        for ti, k in enumerate(tracks):
            g = k.gate()
            for di, d in enumerate(dets):
                dist = np.hypot(*(d[:2] - k.x[:2]))
                if dist <= g:
                    pairs.append((dist / g, ti, di))
        pairs.sort()
        used_t, used_d, out = set(), set(), []
        for _, ti, di in pairs:
            if ti not in used_t and di not in used_d:
                used_t.add(ti)
                used_d.add(di)
                out.append((tracks[ti], di))
        return out, [k for i, k in enumerate(tracks) if i not in used_t], [i for i in range(len(dets)) if i not in used_d]

    def step(self, t_us, probs, boxes):
        """One frame ending at t_us. probs (n,), boxes (n, 4) full-resolution. Returns the live tracks."""
        self.frame_index += 1
        self.t_us = t_us
        probs = np.asarray(probs, float).reshape(-1)
        dets = np.array([to_cxcywh(b) for b in np.asarray(boxes, float).reshape(-1, 4)]).reshape(-1, 4)
        for k in self.tracks:                                          # predict
            k.x = F @ k.x
            k.P = F @ k.P @ F.T + Q
        high, low = np.flatnonzero(probs >= HIGH_PROB), np.flatnonzero(probs < HIGH_PROB)
        m1, left, un_high = self._match(self.tracks, dets[high])        # stage 1: high to all tracks
        m2, left, _ = self._match(left, dets[low])                      # stage 2: low to the tracks still unmatched
        for k, di in [(k, high[i]) for k, i in m1] + [(k, low[i]) for k, i in m2]:
            S = H @ k.P @ H.T + R
            K = k.P @ H.T @ np.linalg.inv(S)
            k.x = k.x + K @ (dets[di] - H @ k.x)
            k.P = (np.eye(6) - K @ H) @ k.P
            k.hits += 1
            k.misses = 0
        for k in left:
            k.misses += 1
        alive = []
        for k in self.tracks:
            k.trail.append((t_us, float(k.x[0]), float(k.x[1])))
            while k.trail and k.trail[0][0] < t_us - TRAIL_US:
                k.trail.pop(0)
            if not k.active and k.hits >= CONFIRM_HITS and self.frame_index - k.born < CONFIRM_FRAMES:
                k.active = True
            if not k.active and self.frame_index - k.born >= CONFIRM_FRAMES - 1 and k.hits < CONFIRM_HITS:
                continue                                                # tentative: 3 matches within 5 frames, or deleted
            if k.misses > MAX_COAST_FRAMES:
                continue
            alive.append(k)
        for i in un_high:                                               # births
            if probs[high[i]] >= BIRTH_PROB:
                d = dets[high[i]]
                alive.append(KTrack(next(self._ids), np.array([d[0], d[1], 0.0, 0.0, d[2], d[3]]), P0.copy(),
                                    born=self.frame_index))
        self.tracks = alive
        return alive


@dataclass
class Shown:
    id: int
    box: np.ndarray
    coasting: bool
    source: str                   # "detect" or "fallback"
    trail: list = field(default_factory=list)
    score: float = None           # the linked alarm's GRU logit

    @property
    def centre(self):
        return (self.box[:2] + self.box[2:]) / 2


class DetectDisplay:
    def __init__(self):
        self.det = DetectTracker()
        self.fallback = Tracker("fast")
        self._fallback_live = []
        self.links = {"detect": 0, "fallback": 0}

    def alarm(self, t_us, box, score):
        """A voted alarm: confirm the nearest detection track whose predicted centre is inside the grown alarm box,
        or hand the alarm to the fallback "fast" tracker."""
        box = np.asarray(box, float)
        c = (box[:2] + box[2:]) / 2
        lo, hi = box[:2] - LINK_GROW_PX, box[2:] + LINK_GROW_PX
        cands = []
        for k in self.det.tracks:
            p = self.det.predicted_centre(k, t_us)
            if np.all(p >= lo) and np.all(p <= hi):
                cands.append((np.hypot(*(p - c)), k.id, k))
        if cands:
            k = min(cands, key=lambda r: r[:2])[2]
            k.last_alarm_us, k.score = t_us, score
            self.links["detect"] += 1
            return k
        self.links["fallback"] += 1
        return self.fallback.alarm(t_us, box, score)

    def frame(self, t_us, probs, boxes):
        return self.det.step(t_us, probs, boxes)

    def fast_step(self, t_us, x, y):
        self._fallback_live = self.fallback.step(t_us, x, y)
        return self._fallback_live

    def shown(self, t_us):
        out = []
        for k in self.det.tracks:
            if k.last_alarm_us is None:
                continue
            age = t_us - k.last_alarm_us
            if age <= ALARM_TIMEOUT_US:
                out.append(Shown(k.id, k.box, age > COAST_AFTER_US, "detect", list(k.trail), k.score))
        for k in self._fallback_live:                                   # Tracker("fast") applies the same 0.3 s / 1 s rule
            out.append(Shown(FALLBACK_ID_OFFSET + k.id, k.box, k.coasting, "fallback", list(k.trail), k.score))
        return out


def _self_check():
    rng = np.random.default_rng(0)
    det = lambda cx, cy, s=20, p=0.9: (np.array([p]), np.array([[cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2]]))

    # 1. a target at 1,500 px/s with one detection per frame: within 3 px, one id
    tr, ids, errs = DetectTracker(), set(), []
    for f in range(1, 61):
        t = f * FRAME_STEP_US
        cx, cy = 100 + 1500 * t / 1e6, 300.0
        live = tr.step(t, *det(cx + rng.normal(0, 1), cy + rng.normal(0, 1)))
        ids |= {k.id for k in live}
        if f > 15:
            errs.append(min(np.hypot(*(k.centre - (cx, cy))) for k in live))
    assert len(ids) == 1, f"1500 px/s target: ids {ids}"
    assert max(errs) < 3, f"1500 px/s target: error up to {max(errs):.1f} px"

    # 2. a 10-frame detection gap keeps the id
    tr, ids = DetectTracker(), set()
    for f in range(1, 61):
        t = f * FRAME_STEP_US
        cx = 200 + 300 * t / 1e6
        live = tr.step(t, *(det(cx, 200.0) if not 25 <= f < 35 else (np.zeros(0), np.zeros((0, 4)))))
        ids |= {k.id for k in live}
    assert len(ids) == 1 and np.hypot(*(live[0].centre - (cx, 200))) < 3, (ids, live[0].centre, cx)

    # 3. two crossing targets keep their ids
    tr, first = DetectTracker(), {}
    for f in range(1, 61):
        t = f * FRAME_STEP_US
        a = (100 + 600 * t / 1e6, 100 + 300 * t / 1e6)                 # moving right-down
        b = (700 - 600 * t / 1e6, 100 + 300 * t / 1e6)                  # moving left-down, crosses a at f = 15
        pa, ba = det(*a)
        pb, bb = det(*b)
        live = tr.step(t, np.concatenate([pa, pb]), np.concatenate([ba, bb]))
        if f == 10:
            first = {k.id: np.sign(k.x[2]) for k in live}
    assert len(first) == 2 and {k.id: np.sign(k.x[2]) for k in live} == first, (first, [(k.id, k.x[2]) for k in live])

    # 4. nothing is displayed before an alarm, and only for 1 s after it
    disp = DetectDisplay()
    for f in range(1, 91):
        t = f * FRAME_STEP_US
        cx = 300 + 200 * t / 1e6
        disp.frame(t, *det(cx, 300.0))
        if f < 30:
            assert not disp.shown(t), "a box was shown before any alarm"
        if f == 30:
            k = disp.alarm(t, (cx - 60, 270, cx + 10, 330), 1.0)        # a swept alarm box behind the drone
            assert disp.links == {"detect": 1, "fallback": 0} and isinstance(k, KTrack)
        if 30 <= f < 30 + 9:
            s = disp.shown(t)
            assert len(s) == 1 and not s[0].coasting and s[0].source == "detect"
        if f == 45:
            assert disp.shown(t)[0].coasting
        if f >= 30 + 31:
            assert not disp.shown(t), "a box was shown more than 1 s after its alarm"

    # 5. an alarm with no detection track goes to the fallback, which is shown the same way
    disp = DetectDisplay()
    disp.frame(FRAME_STEP_US, np.zeros(0), np.zeros((0, 4)))
    disp.alarm(FRAME_STEP_US, (500, 500, 520, 520), 1.0)
    assert disp.links == {"detect": 0, "fallback": 1}
    t = FRAME_STEP_US + FAST_STEP_US
    disp.fast_step(t, rng.uniform(500, 520, 50), rng.uniform(500, 520, 50))
    s = disp.shown(t)
    assert len(s) == 1 and s[0].source == "fallback" and s[0].id > FALLBACK_ID_OFFSET
    print("tracker_detect self-checks passed")


def bench(n=300, recording="train/206"):
    """Plan E17 step 4: the detector on one 640x480 frame (batch 1, as live) and one tracker update with 1-3 tracks."""
    import platform
    import time

    import torch

    from src import finder_cnn
    from src.data.fred_detection import FRAME_US
    from src.frame_detections import detections

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = finder_cnn.load_detector("runs/fred-detector-phase3", 0).to(device)
    x, y, t, p = finder_cnn.load_events(recording)                     # a training recording, cropped to the VGA sensor
    ends = np.linspace(2e6, int(t[-1]) - 1e6, n).astype(np.int64)
    frames = []
    for e in ends:
        a, b = np.searchsorted(t, [e - FRAME_US, e])
        keep = (x[a:b] < 640) & (y[a:b] < 480) & (p[a:b] < 2)
        idx = (p[a:b][keep].astype(np.int64) * 480 + y[a:b][keep]) * 640 + x[a:b][keep]
        frames.append(np.bincount(idx, minlength=2 * 480 * 640).reshape(2, 480, 640).clip(max=255).astype(np.uint8))
    det_ms, trk_ms = [], {1: [], 2: [], 3: []}
    with torch.inference_mode():
        for f in frames[:10]:                                           # warm-up
            detections(torch.from_numpy(f[None]), model, device)
        for f in frames:
            t0 = time.perf_counter()
            detections(torch.from_numpy(f[None]), model, device)
            if device == "cuda":
                torch.cuda.synchronize()
            det_ms.append((time.perf_counter() - t0) * 1e3)
    rng = np.random.default_rng(0)
    for n_tracks in trk_ms:
        tr = DetectTracker()
        pos = rng.uniform(100, 500, (n_tracks, 2))
        for f in range(1, n + 1):
            pos += rng.normal(0, 3, pos.shape)
            boxes = np.concatenate([pos - 10, pos + 10], axis=1)
            clutter = rng.uniform(0, 600, (4, 2))
            boxes = np.concatenate([boxes, np.concatenate([clutter, clutter + 15], axis=1)])
            probs = np.concatenate([np.full(n_tracks, 0.9), rng.uniform(0.1, 0.5, 4)])
            t0 = time.perf_counter()
            tr.step(f * FRAME_STEP_US, probs, boxes)
            if f > 10:
                trk_ms[n_tracks].append((time.perf_counter() - t0) * 1e3)
    q = lambda v: f"mean {np.mean(v):.2f} ms, p95 {np.percentile(v, 95):.2f} ms"
    total = np.array(det_ms) + np.array(trk_ms[3][:len(det_ms)] + [np.mean(trk_ms[3])] * max(0, len(det_ms) - len(trk_ms[3])))
    report = {"device": device, "machine": f"{platform.machine()} {platform.processor()}", "torch_threads": torch.get_num_threads(),
              "detector_ms": det_ms, "tracker_ms": trk_ms}
    print(f"device {device} ({report['machine']}, {report['torch_threads']} threads)")
    print(f"detector, 640x480 batch 1: {q(det_ms)}")
    for k, v in trk_ms.items():
        print(f"tracker update, {k} track(s) + 4 clutter detections: {q(v)}")
    print(f"detector + tracker (3 tracks): {q(total)}; budget 33.3 ms per frame -> "
          f"{'30 Hz' if np.percentile(total, 95) <= 33.3 else 'over budget: run the detector every 2nd frame (15 Hz)'}")
    return report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, metavar="OUT", help="plan E17 step 4: time the detector and the tracker, write OUT")
    args = ap.parse_args()
    _self_check()
    if args.bench:
        args.bench.write_text(json.dumps(bench(), indent=1) + "\n")
