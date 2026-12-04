"""Compiled per-event loops for the live demo (numba): the noise filter and the event images.

They run without the GIL, so the camera reader thread can filter while the main loop works, and they cost about
the same with 10 events as with 10,000 (numpy's bincount pays for the whole 2 x 480 x 640 image on every call).

python -m src.event_kernels      # check them against the numpy versions they replace, and time them
"""

import time

import numpy as np
from numba import njit

ON, OFF, BACKGROUND = (235, 235, 235), (200, 120, 40), 18    # BGR display colours


@njit(nogil=True, cache=True)
def _neighbour_filter(x, y, t, last, window_us):
    height, width = last.shape
    keep = np.zeros(len(x), np.bool_)
    for i in range(len(x)):
        xi, yi, ti = x[i], y[i], t[i]
        if xi < 0 or yi < 0 or xi >= width or yi >= height:
            continue
        for yy in range(max(yi - 1, 0), min(yi + 2, height)):
            for xx in range(max(xi - 1, 0), min(xi + 2, width)):
                if (yy != yi or xx != xi) and ti - last[yy, xx] <= window_us:
                    keep[i] = True
                    break
            if keep[i]:
                break
        last[yi, xi] = ti
    return keep


class NoiseFilter:
    """Background-activity filter (Delbruck 2008): keep an event when one of its 8 neighbours fired in the last
    window_us. Sensor noise and light flicker give spatially isolated events, which it drops; edges of moving
    objects fire neighbouring pixels together, which it keeps. On 20261130-212357 at 5 ms it dropped 79% of the
    empty room's events and kept 56% of the events in busy seconds. Feed it events in time order."""

    def __init__(self, width, height, window_us):
        self.last = np.full((height, width), np.iinfo(np.int64).min // 2, np.int64)
        self.window_us = window_us

    def __call__(self, x, y, t):
        return _neighbour_filter(x, y, t, self.last, self.window_us)


@njit(nogil=True, cache=True)
def count_frame(x, y, p, width, height):
    """[2, height, width] uint8 event counts per polarity, saturating at 255; events off the sensor are skipped.
    Equal to bincount(...).reshape(2, height, width).clip(max=255).astype(uint8)."""
    img = np.zeros((2, height, width), np.uint8)
    for i in range(len(x)):
        xi, yi, pi = x[i], y[i], int(p[i])
        if 0 <= xi < width and 0 <= yi < height and 0 <= pi < 2 and img[pi, yi, xi] < 255:
            img[pi, yi, xi] += 1
    return img


@njit(nogil=True, cache=True)
def event_image(x, y, p, width, height):
    """[height, width, 3] BGR view: a pixel with an ON event is light grey, else one with an OFF event is blue."""
    seen = np.zeros((height, width), np.uint8)
    for i in range(len(x)):
        xi, yi, pi = x[i], y[i], int(p[i])
        if 0 <= xi < width and 0 <= yi < height and 0 <= pi < 2:
            seen[yi, xi] |= 1 << pi
    img = np.empty((height, width, 3), np.uint8)
    for yy in range(height):
        for xx in range(width):
            s = seen[yy, xx]
            colour = ON if s & 2 else (OFF if s & 1 else (BACKGROUND, BACKGROUND, BACKGROUND))
            img[yy, xx, 0], img[yy, xx, 1], img[yy, xx, 2] = colour
    return img


@njit(nogil=True, cache=True)
def _box_count(x, y, x1, y1, x2, y2):
    n = 0
    for i in range(len(x)):
        if x[i] >= x1 and x[i] < x2 and y[i] >= y1 and y[i] < y2:
            n += 1
    return n


@njit(nogil=True, cache=True)
def _box_fill(x, y, t, p, w0, x1, y1, x2, y2, wdiv, hdiv, tt, pp, xn, yn, ts):
    k = 0
    for i in range(len(x)):
        if x[i] >= x1 and x[i] < x2 and y[i] >= y1 and y[i] < y2:
            tt[k] = (t[i] - w0) / 1000.0
            pp[k] = p[i]
            xn[k] = np.float32((x[i] - x1) / wdiv)
            yn[k] = np.float32((y[i] - y1) / hdiv)
            ts[k] = t[i]
            k += 1


def box_events(x, y, t, p, box, w0):
    """The events inside box [x1, y1, x2, y2) (half-open, as gru_score's mask), ready for packets_from_events:
    (ms since w0 as float64, polarity, x and y as float32 fractions of the box, and their raw times). Two compiled
    passes instead of numpy's mask, its sum, the mask again and four gathers (95 ms of 175 on a 10 M-event window);
    the arithmetic is numpy's (float64, then rounded to float32), so the packets are bit-identical."""
    x1, y1, x2, y2 = (float(v) for v in box)
    wdiv, hdiv = float(max(x2 - x1, 1)), float(max(y2 - y1, 1))
    n = _box_count(x, y, x1, y1, x2, y2)
    tt, pp, ts = np.empty(n, np.float64), np.empty(n, np.float32), np.empty(n, np.int64)
    xn, yn = np.empty(n, np.float32), np.empty(n, np.float32)
    _box_fill(x, y, t, p, int(w0), x1, y1, x2, y2, wdiv, hdiv, tt, pp, xn, yn, ts)
    return tt, pp, xn, yn, ts


def warm_up():
    """Compile (or load from cache) for the dtypes the live demo uses, before the camera starts."""
    x, y, t, p = np.zeros(1, np.int32), np.zeros(1, np.int32), np.zeros(1, np.int64), np.zeros(1, np.float32)
    NoiseFilter(4, 4, 1)(x, y, t)
    count_frame(x, y, p, 4, 4)
    event_image(x, y, p, 4, 4)
    box_events(x, y, t, p, np.array([0.0, 0.0, 1.0, 1.0]), 0)


def _check():
    rng = np.random.default_rng(0)
    width, height, n = 640, 480, 2_000_000
    x, y = rng.integers(0, width, n).astype(np.int32), rng.integers(0, height, n).astype(np.int32)
    p, t = rng.integers(0, 2, n).astype(np.float32), np.sort(rng.integers(0, 1_000_000, n)).astype(np.int64)
    x[:5000], y[:5000], p[:5000] = 7, 9, 1                                 # one pixel past 255 events
    warm_up()

    idx = (p.astype(np.int64) * height + y) * width + x
    old = np.bincount(idx, minlength=2 * height * width).reshape(2, height, width).clip(max=255).astype(np.uint8)
    assert (count_frame(x, y, p, width, height) == old).all(), "count_frame differs from bincount"

    on, off = old[1], old[0]
    ref = np.full((height, width, 3), BACKGROUND, np.uint8)
    ref[off > 0], ref[on > 0] = OFF, ON
    assert (event_image(x, y, p, width, height) == ref).all(), "event_image differs from the numpy view"

    last = {}                                                              # brute force on a small sample
    keep = NoiseFilter(width, height, 5_000)(x[:20000], y[:20000], t[:20000])
    for i in range(20000):
        near = [last.get((x[i] + dx, y[i] + dy), -10**12) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
        assert keep[i] == (t[i] - max(near) <= 5_000), f"filter differs at event {i}"
        last[(x[i], y[i])] = t[i]

    for name, fn in (("count_frame", lambda a: count_frame(x[:a], y[:a], p[:a], width, height)),
                     ("bincount (old)", lambda a: np.bincount(idx[:a], minlength=2 * height * width)
                      .reshape(2, height, width).clip(max=255).astype(np.uint8)),
                     ("event_image", lambda a: event_image(x[:a], y[:a], p[:a], width, height)),
                     ("noise filter", lambda a: NoiseFilter(width, height, 5_000)(x[:a], y[:a], t[:a]))):
        for a in (1_000, 1_000_000):
            s = time.perf_counter()
            for _ in range(5):
                fn(a)
            print(f"{name:15s} {a:>9,} events: {(time.perf_counter() - s) / 5 * 1e3:6.2f} ms")
    for box in (np.array([100.4, 50.0, 260.7, 199.9]), np.array([0.0, 0.0, 640.0, 480.0]), np.array([300.2, 7.0, 300.9, 9.5]),
                np.minimum(np.array([600.5, 400.0, 700.0, 520.0], np.float32), [width, height, width, height])):
        w0 = 123_456                                                        # box_events = gru_score's numpy, bit for bit
        inside = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
        want = ((t[inside] - w0) / 1000.0, p[inside],
                ((x[inside] - box[0]) / max(box[2] - box[0], 1)).astype(np.float32),
                ((y[inside] - box[1]) / max(box[3] - box[1], 1)).astype(np.float32), t[inside])
        got = box_events(x, y, t, p, box, w0)
        assert all(g.dtype == w.dtype and np.array_equal(g, w) for g, w in zip(got, want)), f"box_events differs for {box}"
    print("event_kernels: all checks passed")


if __name__ == "__main__":
    _check()
