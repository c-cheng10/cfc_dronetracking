"""Blade-frequency detector: find a spinning propeller by the sharp peak its blades put in a cell's event rate.

python -m src.blade_detector --check                                              # synthetic, no data needed
python -m src.blade_detector fit --converted data/FRED_silky/t1 --out runs/blade/t1.json       # threshold, training
python -m src.blade_detector score --converted data/FRED_silky/t1 --fit runs/blade/t1.json --out runs/blade/t1_val.json

Each 0.5 s window, on a grid of 32 px cells at 16 px steps (each cell overlaps its neighbours by half, so a drone on a
cell edge still falls inside one cell): count the cell's events in 0.5 ms bins (1,000 bins, 2 kHz), take the FFT
with a Hann taper, and in 150-1000 Hz find the highest peak. The cell's score is that peak over the band's median.
Random noise has a flat spectrum, so its score stays low however many events it adds; a propeller passing its blades
at a steady rate puts most of its power in one bin. The window's result is the best-scoring cell with at least
MIN_EVENTS events. No training: the only fitted number is the threshold.

Not drones but periodic: mains-powered lights flicker at twice the mains frequency and its multiples, so peaks within
4 Hz of a multiple of 120 Hz (60 Hz mains, Canada; --mains 50 for 100 Hz) are skipped. That costs drones whose blades
pass at 240 or 360 Hz in the 8 Hz around those values. Lamp flicker is close to a sine wave; a source pulsing sharply at
a mains harmonic has overtones above 1000 Hz that fold back into the band (1080 Hz appears at 920) and are not
skipped.

Steady sources: a lamp, a fan or a motor holds one frequency in one place, while a drone's blade rate drifts with
throttle (on our close-range clip, consecutive windows peak at 278, 320, 290, 306, 312 and 304 Hz). As in Phase 1's
peak stability, a cell's peak is rejected when that cell peaked within STABLE_HZ of it in at least STABLE_FRAC of the
windows 0.5-2 s earlier that had a peak there. Only past windows are used, so it runs live; windows must arrive in
time order (a gap of more than 2 s clears the history). A drone holding its blade rate within 2 Hz for 2 s in one
cell would be rejected too. Insects are not rejected.

Blade-pass rates in FRED's Phase 3 training drones (Phase 1 CSV peaks with score 8 or more), 10th-90th percentile:
DJI Mini 3 194-256 Hz, Mini 2 288-346, Tello 510-644, Betafpv air75 342-977. Ours (December 1): 278-336 Hz.

fit: on the converted single-drone training recordings, every window's best cell away from all drones (cells overlapping any
labelled drone box widened by MARGIN_PX are left out) gives the background distribution; the threshold is the score
that background windows exceed at FA_PER_MIN false alarms per minute (one window every 0.25 s). Validation is not used.
Two-drone recordings are left out of the fit: in train/211, 213 and 215 the high background cells sit 50-90 px from
the labelled drone at 300-346 Hz, a second drone or a drone's shadow (props flicker the light at blade rate too) that
isn't labelled in those windows. The first second of every recording is skipped.
score: on validation, per drone window (as src/eval_silky.py defines it), whether the best cell over threshold sits on
the drone (its centre inside the drone's swept box widened by MARGIN_PX), by drone size on our camera; and the
false alarms per minute from cells away from drones.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from src import phase1_find as finder
from src.data import silky_convert as silky

CELL, STEP = 32, 16
BIN_US = 500
NBINS = finder.WIN_US // BIN_US                      # 1000
BAND = (150.0, 1000.0)
MIN_EVENTS = 100
FLICKER_TOL_HZ = 4.0
MARGIN_PX = 8
FA_PER_MIN = 1.0
STABLE_HZ = 2.0                 # one FFT bin
STABLE_LOOKBACK = range(2, 9)   # earlier windows 0.5-2 s back (at 0.25 s steps; nearer ones overlap this one)
STABLE_FRAC = 0.5
SKIP_START_US = 1_000_000      # every recording's first second (a 366 Hz burst at the start of several FRED recordings)
SIDES = ((0, 10), (10, 20), (20, 32), (32, 64), (64, 10_000))


# Counting is one compiled pass over the window's events (December 3): the numpy version made about a dozen passes
# (time bin, range checks, tile index, bincount, and box_score again for the CNN's box), 130-500 ms on windows of
# 4-10 M events. The counts are integers either way, so every score is unchanged; _check compares with the numpy code.
@njit(nogil=True, cache=True)
def _tile_counts(x, y, t, w0, width, height, tx, hist, total):
    """hist[tile, bin] += 1 and total[tile] += 1 for every event in [w0, w0 + NBINS bins) on the sensor."""
    nbins = hist.shape[1]
    for i in range(len(t)):
        d = t[i] - w0
        if d < 0:
            continue
        b = d // BIN_US
        if b >= nbins:
            continue
        xi, yi = x[i], y[i]
        if xi < 0 or xi >= width or yi < 0 or yi >= height:
            continue
        k = (yi // STEP) * tx + xi // STEP
        hist[k, b] += 1
        total[k] += 1


@njit(nogil=True, cache=True)
def _box_counts(x, y, t, w0, x1, y1, x2, y2, out):
    """out[bin] += 1 for every event in the window inside [x1, x2) x [y1, y2); returns how many."""
    nbins, n = out.shape[0], 0
    for i in range(len(t)):
        d = t[i] - w0
        if d < 0:
            continue
        b = d // BIN_US
        if b < nbins and x[i] >= x1 and x[i] < x2 and y[i] >= y1 and y[i] < y2:
            out[b] += 1
            n += 1
    return n


@njit(nogil=True, cache=True)
def _time_counts(t, w0, out):
    """out[bin] += 1 for every time in the window; returns how many."""
    nbins, n = out.shape[0], 0
    for i in range(len(t)):
        d = t[i] - w0
        if d >= 0 and d // BIN_US < nbins:
            out[d // BIN_US] += 1
            n += 1
    return n


class BladeDetector:
    def __init__(self, width, height, mains_hz=60, threshold=None):
        self.width, self.height, self.threshold = width, height, threshold
        self.tx, self.ty = -(-width // STEP), -(-height // STEP)          # 16 px tiles
        self.cx, self.cy = self.tx - 1, self.ty - 1                        # 32 px cells = 2x2 tiles
        f = np.fft.rfftfreq(NBINS, BIN_US / 1e6)
        flicker = np.abs(f - 2 * mains_hz * np.round(f / (2 * mains_hz))) <= FLICKER_TOL_HZ
        self.band = (f >= BAND[0]) & (f <= BAND[1])
        self.allowed = ~flicker[self.band]
        self.freqs = f[self.band]
        self.hann = np.hanning(NBINS).astype(np.float32)
        self.history = np.full((max(STABLE_LOOKBACK) + 1, self.cx * self.cy), np.nan, np.float32)   # peak Hz per cell
        self.last_w0 = None
        self.hist = np.zeros((self.tx * self.ty, NBINS), np.int32)        # reused every window
        self.total = np.zeros(self.tx * self.ty, np.int64)
        e = np.zeros(1, np.int32)                                           # compile (or load) the kernels now
        _tile_counts(e, e, np.array([-1], np.int64), 0, width, height, self.tx, self.hist, self.total)
        _box_counts(e, e, np.array([-1], np.int64), 0, 0.0, 0.0, 1.0, 1.0, np.zeros(NBINS, np.int64))
        _time_counts(np.array([-1], np.int64), 0, np.zeros(NBINS, np.int64))

    def cells(self, x, y, t, w0):
        """Every cell with at least MIN_EVENTS events: (cell x0, cell y0, events, peak Hz, score), as arrays."""
        self.hist.fill(0)
        self.total.fill(0)
        _tile_counts(x, y, t, int(w0), self.width, self.height, self.tx, self.hist, self.total)
        tt = self.total.reshape(self.ty, self.tx)
        n = (tt[:-1, :-1] + tt[1:, :-1] + tt[:-1, 1:] + tt[1:, 1:]).reshape(-1).astype(np.float32)   # per 32 px cell
        sel = np.flatnonzero(n >= MIN_EVENTS)
        if not len(sel):
            return (np.zeros(0, int),) * 2 + (np.zeros(0),) * 3
        cy, cx = sel // self.cx, sel % self.cx                              # a cell is 2x2 tiles; sum only those kept
        top, bottom = cy * self.tx + cx, (cy + 1) * self.tx + cx
        h = self.hist
        cell = (h[top] + h[bottom] + h[top + 1] + h[bottom + 1]).astype(np.float32)   # = the numpy version's cell[sel]
        sig = cell - cell.mean(1, keepdims=True)
        mag = np.abs(np.fft.rfft(sig * self.hann, axis=1))[:, self.band]
        med = np.median(mag, 1)
        peak = np.where(self.allowed, mag, 0).argmax(1)
        score = mag[np.arange(len(sel)), peak] / np.maximum(med, 1e-9)
        hz = self.freqs[peak]
        steady = self._steady(w0, sel, hz)
        return (sel[~steady] % self.cx * STEP, sel[~steady] // self.cx * STEP, n[sel][~steady], hz[~steady],
                score[~steady])

    def _steady(self, w0, sel, hz):
        """Update the per-cell peak history with this window and say which of sel held a steady peak before it."""
        if self.last_w0 is None or not 0 < w0 - self.last_w0 <= 2_000_000:
            self.history[:] = np.nan
        elif w0 - self.last_w0 > finder.HOP_US:                          # skipped windows leave empty rows
            for _ in range(int(round((w0 - self.last_w0) / finder.HOP_US)) - 1):
                self.history = np.roll(self.history, 1, 0)
                self.history[0] = np.nan
        self.last_w0 = w0
        self.history = np.roll(self.history, 1, 0)
        self.history[0] = np.nan
        self.history[0, sel] = hz
        if not len(sel):
            return np.zeros(0, bool)
        past = self.history[list(STABLE_LOOKBACK)][:, sel]                 # [lookback, cells]
        have = ~np.isnan(past)
        same = have & (np.abs(past - hz[None]) <= STABLE_HZ + 1e-6)
        return (have.sum(0) >= 2) & (same.sum(0) >= STABLE_FRAC * np.maximum(have.sum(0), 1))

    def window(self, x, y, t, w0, exclude=None):
        """Best cell -> (box [x1, y1, x2, y2], score, Hz, events), or (None, 0, None, 0). exclude: [n, 4] boxes whose
        overlapping cells are skipped (fit uses it to keep drones out of the background)."""
        return self.best(self.cells(x, y, t, w0), exclude)

    @staticmethod
    def best(cells, exclude=None):
        """window() on cells already computed."""
        cx, cy, n, hz, score = cells
        if exclude is not None and len(exclude) and len(cx):
            e = np.asarray(exclude, float)
            hit = ((cx[:, None] < e[None, :, 2] + MARGIN_PX) & (cx[:, None] + CELL > e[None, :, 0] - MARGIN_PX)
                   & (cy[:, None] < e[None, :, 3] + MARGIN_PX) & (cy[:, None] + CELL > e[None, :, 1] - MARGIN_PX)).any(1)
            cx, cy, n, hz, score = (v[~hit] for v in (cx, cy, n, hz, score))
        if not len(cx):
            return None, 0.0, None, 0
        i = int(score.argmax())
        return [int(cx[i]), int(cy[i]), int(cx[i]) + CELL, int(cy[i]) + CELL], float(score[i]), float(hz[i]), int(n[i])

    def box_score(self, x, y, t, w0, box):
        """The FFT score of every event inside box (the CNN's box): one count signal, no search over cells, so the
        background has no 360-way maximum to beat. -> (score, peak Hz, events); (0, None, n) under MIN_EVENTS."""
        counts = np.zeros(NBINS, np.int64)
        n = int(_box_counts(x, y, t, int(w0), float(box[0]), float(box[1]), float(box[2]), float(box[3]), counts))
        return self._box_fft(counts, n)

    def box_score_times(self, t, w0):
        """box_score from the box's events already selected (event_kernels.box_events): only their times are needed,
        so the window's other events aren't read again."""
        counts = np.zeros(NBINS, np.int64)
        return self._box_fft(counts, int(_time_counts(t, int(w0), counts)))

    def _box_fft(self, counts, n):
        if n < MIN_EVENTS:
            return 0.0, None, n
        c = counts.astype(np.float32)
        mag = np.abs(np.fft.rfft((c - c.mean()) * self.hann))[self.band]
        peak = int(np.where(self.allowed, mag, 0).argmax())
        return float(mag[peak] / max(float(np.median(mag)), 1e-9)), float(self.freqs[peak]), n

    def alarm(self, score):
        return self.threshold is not None and score > self.threshold


class _NumpyBlade(BladeDetector):
    """The numpy counting used before December 3, kept only for checking the compiled one against it."""

    def cells(self, x, y, t, w0):
        b = ((t - w0) // BIN_US).astype(np.int64)
        ok = (b >= 0) & (b < NBINS) & (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        tile = (y[ok] // STEP).astype(np.int64) * self.tx + (x[ok] // STEP).astype(np.int64)
        c = np.bincount(tile * NBINS + b[ok], minlength=self.tx * self.ty * NBINS)
        c = c.reshape(self.ty, self.tx, NBINS).astype(np.float32)
        cell = (c[:-1, :-1] + c[1:, :-1] + c[:-1, 1:] + c[1:, 1:]).reshape(-1, NBINS)
        n = cell.sum(1)
        sel = np.flatnonzero(n >= MIN_EVENTS)
        if not len(sel):
            return (np.zeros(0, int),) * 2 + (np.zeros(0),) * 3
        sig = cell[sel] - cell[sel].mean(1, keepdims=True)
        mag = np.abs(np.fft.rfft(sig * self.hann, axis=1))[:, self.band]
        med = np.median(mag, 1)
        peak = np.where(self.allowed, mag, 0).argmax(1)
        score = mag[np.arange(len(sel)), peak] / np.maximum(med, 1e-9)
        hz = self.freqs[peak]
        steady = self._steady(w0, sel, hz)
        return (sel[~steady] % self.cx * STEP, sel[~steady] // self.cx * STEP, n[sel][~steady], hz[~steady],
                score[~steady])

    def box_score(self, x, y, t, w0, box):
        b = ((t - w0) // BIN_US).astype(np.int64)
        inside = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3]) & (b >= 0) & (b < NBINS)
        n = int(inside.sum())
        if n < MIN_EVENTS:
            return 0.0, None, n
        c = np.bincount(b[inside], minlength=NBINS).astype(np.float32)
        mag = np.abs(np.fft.rfft((c - c.mean()) * self.hann))[self.band]
        peak = int(np.where(self.allowed, mag, 0).argmax())
        return float(mag[peak] / max(float(np.median(mag)), 1e-9)), float(self.freqs[peak]), n


def same_cells(a, b):
    """Two cells() results hold the same cells, events, peaks and scores, bit for bit."""
    return all(np.array_equal(u, v) for u, v in zip(a, b))


def recording_windows(det, root, name):
    """Per window of one converted recording: drone windows' info, the best cell overall and away from drones.
    The detector's history is cleared at the start, as for a new run."""
    det.last_w0 = None
    from src.eval_silky import load
    x, y, t, _ = load(root, name)
    tracks = silky.load_tracks(silky.sequence_root(root, name))
    rows = []
    multi = len(tracks) > 1
    for w0 in np.arange(SKIP_START_US, int(t[-1]) - finder.WIN_US + 1, finder.HOP_US):
        a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
        gts = finder.gt_in_window(tracks, w0, w0 + finder.WIN_US)
        boxes = np.array([g[2] for g in gts]).reshape(-1, 4)
        drones = [g for g in gts if g[3] >= finder.MIN_GT_FRAMES]
        cells = det.cells(x[a:b], y[a:b], t[a:b], int(w0))
        best, away = det.best(cells), det.best(cells, exclude=boxes)
        on = False
        if best[0] is not None and drones:
            mx, my = (best[0][0] + best[0][2]) / 2, (best[0][1] + best[0][3]) / 2
            on = any(g[2][0] - MARGIN_PX <= mx <= g[2][2] + MARGIN_PX and g[2][1] - MARGIN_PX <= my <= g[2][3] + MARGIN_PX
                     for g in drones)
        rows.append({"sequence": name, "multi_drone": multi, "w0": int(w0), "classes": sorted({g[1] for g in drones}),
                     "side": float(max(max(g[2][2] - g[2][0], g[2][3] - g[2][1]) for g in drones)) if drones else None,
                     "best_score": best[1], "best_hz": best[2], "best_on_drone": on,
                     "away_score": away[1], "away_hz": away[2]})
    return rows


def fit(args):
    det = BladeDetector(silky.OUT_W, silky.OUT_H, args.mains)
    names = silky.sequences(["phase3-train"])
    rows, skipped = [], []
    for name in names:
        if len(silky.load_tracks(silky.sequence_root(args.converted, name))) > 1:
            skipped.append(name)                        # a second drone, or its shadow, is often unlabelled
            continue
        rows += recording_windows(det, args.converted, name)
        print(f"{name}: {len(rows)} windows so far", flush=True)
    away = np.array([r["away_score"] for r in rows])
    minutes = len(rows) * finder.HOP_US / 60e6
    k = int(FA_PER_MIN * minutes)                       # windows allowed over threshold
    threshold = float(np.sort(away)[::-1][k]) if k < len(away) else 0.0
    result = {"threshold": threshold, "fa_per_min_target": FA_PER_MIN, "mains_hz": args.mains, "windows": len(rows),
              "minutes": round(minutes, 2), "training": [n for n in names if n not in skipped], "skipped_multi_drone": skipped,
              "background_score_percentiles": {p: float(np.percentile(away, p)) for p in (50, 90, 99, 99.9)}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=1))


def summarise(rows, threshold):
    drone = [r for r in rows if r["classes"]]
    minutes = len(rows) * finder.HOP_US / 60e6
    hit = lambda r: r["best_on_drone"] and r["best_score"] > threshold
    out = {"windows": len(rows), "drone_windows": len(drone),
           "detected_on_drone": round(sum(map(hit, drone)) / len(drone), 4) if drone else None,
           "false_alarms_per_min": round(sum(r["away_score"] > threshold for r in rows) / minutes, 2) if minutes else None}
    for lo, hi in SIDES:
        sub = [r for r in drone if lo <= r["side"] < hi]
        out[f"side {lo}-{hi}"] = {"drone_windows": len(sub),
                                  "detected_on_drone": round(sum(map(hit, sub)) / len(sub), 4) if sub else None}
    return out


def score(args):
    fitted = json.loads(args.fit.read_text())
    det = BladeDetector(silky.OUT_W, silky.OUT_H, fitted["mains_hz"], fitted["threshold"])
    names = silky.sequences(args.sequences)
    rows = []
    for name in names:
        rows += recording_windows(det, args.converted, name)
    by_class = {}
    for r in rows:
        for c in r["classes"]:
            by_class.setdefault(c, []).append(r)
    result = {"fit": str(args.fit), "threshold": det.threshold, "sequences": names,
              "all": summarise(rows, det.threshold),
              "single_drone_recordings": summarise([r for r in rows if not r["multi_drone"]], det.threshold),
              "by_class": {c: summarise(rs, det.threshold) for c, rs in sorted(by_class.items())}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["all"], indent=1))


def _check():
    """A 6x6 px patch blinking at 300 Hz in random noise: found at its cell and frequency; noise alone scores low; a
    wall flickering sinusoidally at 360 Hz (a mains harmonic) scores low."""
    rng = np.random.default_rng(0)
    det = BladeDetector(426, 240)
    def scene(hz, with_drone=True):
        nt = rng.integers(0, finder.WIN_US, 40_000)
        x, y = rng.integers(0, 426, len(nt)), rng.integers(0, 240, len(nt))
        if with_drone:
            k = np.arange(0, finder.WIN_US, 1e6 / hz)                       # one blade pass every 1/hz s
            dt = (k[:, None] + rng.normal(0, 150, (len(k), 20))).ravel()   # 20 events per pass, 0.15 ms spread
            dt = dt[(dt >= 0) & (dt < finder.WIN_US)]
            x = np.concatenate([x, 200 + rng.integers(0, 6, len(dt))])
            y = np.concatenate([y, 100 + rng.integers(0, 6, len(dt))])
            nt = np.concatenate([nt, dt])
        o = np.argsort(nt)
        return x[o], y[o], nt[o].astype(np.int64)
    box, s, hz, n = det.window(*scene(300), 0)
    assert box[0] <= 200 < box[2] and box[1] <= 100 < box[3], box
    assert abs(hz - 300) <= 2 and s > 20, (hz, s)
    _, s_noise, _, _ = det.window(*scene(300, False), 0)
    nt = rng.integers(0, finder.WIN_US, 400_000)                       # a lamp-lit wall: rate ~ 1 + cos(2 pi 120 k t)
    nt = nt[rng.random(len(nt)) < 0.5 * (1 + np.cos(2 * np.pi * 360 * nt / 1e6))]
    fx, fy = 100 + rng.integers(0, 40, len(nt)), 150 + rng.integers(0, 40, len(nt))
    o = np.argsort(nt)
    _, s_flicker, hz_flicker, _ = det.window(fx[o], fy[o], nt[o].astype(np.int64), 0)
    assert s_noise < 10 and s_flicker < 10, (s_noise, s_flicker, hz_flicker)
    steady = BladeDetector(426, 240)                                    # the same 300 Hz patch, still, for 3 s
    xs, ys, ts = scene(300)
    for k in range(12):
        b2, s2, _, _ = steady.window(xs, ys, ts + k * finder.HOP_US, k * finder.HOP_US)
    assert b2 is None or not (b2[0] <= 200 < b2[2] and b2[1] <= 100 < b2[3]), "a steady 300 Hz source was kept"
    drift = BladeDetector(426, 240)                                     # ... and drifting 280-330 Hz: kept
    for k, f in enumerate((280, 320, 290, 306, 312, 304, 330, 296, 316, 286, 300, 324)):
        xs, ys, ts = scene(f)
        b3, s3, h3, _ = drift.window(xs, ys, ts + k * finder.HOP_US, k * finder.HOP_US)
    assert b3[0] <= 200 < b3[2] and b3[1] <= 100 < b3[3], b3
    away = BladeDetector(426, 240).window(*scene(300), 0, exclude=[[198, 98, 208, 108]])
    assert away[0] is None or not (away[0][0] <= 200 < away[0][2] and away[0][1] <= 100 < away[0][3])
    compiled, plain, compared = BladeDetector(426, 240), _NumpyBlade(426, 240), 0
    for k, f in enumerate((280, 320, 290, 306, 312, 304, 330, 296)):     # compiled counting = numpy counting, history too
        xs, ys, ts = scene(f, with_drone=k % 3 != 2)
        xs, ys = xs.copy(), ys.copy()
        xs[:50], ys[:50] = -1, 999                                          # off the sensor: both must skip them
        w0 = k * finder.HOP_US
        args = (xs.astype(np.int32), ys.astype(np.int32), ts + w0 - 1000, w0)   # 1 ms before the window: skipped too
        assert same_cells(compiled.cells(*args), plain.cells(*args)), f"cells differ in window {k}"
        for bx in ([197.5, 97.0, 206.0, 106.3], [0, 0, 426, 240], [300, 200, 301, 201]):
            assert compiled.box_score(*args, bx) == plain.box_score(*args, bx), (k, bx)
            x_, y_, t_, _ = args                                            # the live demo's path: times picked once
            sel = (x_ >= bx[0]) & (x_ < bx[2]) & (y_ >= bx[1]) & (y_ < bx[3])
            assert compiled.box_score_times(t_[sel], w0) == plain.box_score(*args, bx), (k, bx, "times")
            compared += 1
    print(f"ok: 300 Hz patch found at {box} ({hz:.0f} Hz, score {s:.0f}); noise alone scores {s_noise:.1f}; "
          f"a wall flickering at 360 Hz scores {s_flicker:.1f}; "
          f"excluding the patch leaves only other cells; held at 300 Hz for 3 s it is rejected, drifting it is kept; "
          f"compiled counting equals the numpy version in 8 windows and {compared} box scores")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=("fit", "score"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--mains", type=int, default=60, choices=(50, 60))
    ap.add_argument("--sequences", nargs="+", default=["phase3-val"])
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.command is None or args.converted is None or args.out is None:
        ap.error("a command, --converted and --out are required")
    if args.command == "score" and args.fit is None:
        ap.error("score needs --fit")
    (fit if args.command == "fit" else score)(args)


if __name__ == "__main__":
    main()
