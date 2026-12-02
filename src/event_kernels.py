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


def warm_up():
    """Compile (or load from cache) for the dtypes the live demo uses, before the camera starts."""
    x, y, t, p = np.zeros(1, np.int32), np.zeros(1, np.int32), np.zeros(1, np.int64), np.zeros(1, np.float32)
    NoiseFilter(4, 4, 1)(x, y, t)
    count_frame(x, y, p, 4, 4)
    event_image(x, y, p, 4, 4)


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
    print("event_kernels: all checks passed")


if __name__ == "__main__":
    _check()
