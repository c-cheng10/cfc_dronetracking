"""Read a Prophesee EVT3 .raw file (our SilkyEvCam's recordings) with numpy and numba alone, without OpenEB.

python -m src.evt3 runs/live/20261204-151756.raw            # prints events, span and rate; --npy writes them

EVT3 is a stream of 16-bit words after a text header of lines starting with "%". The top 4 bits give the type:
  0x0 EVT_ADDR_Y   y = bits 0-10
  0x2 EVT_ADDR_X   x = bits 0-10, polarity = bit 11: one event at (x, y)
  0x3 VECT_BASE_X  base x = bits 0-10, polarity = bit 11
  0x4 VECT_12      bits 0-11 mark events at base x + i; base x += 12
  0x5 VECT_8       bits 0-7 mark events at base x + i; base x += 8
  0x6 TIME_LOW     time bits 0-11 (us)
  0x8 TIME_HIGH    time bits 12-23; the 24-bit time wraps every 16.8 s, counted here when TIME_HIGH steps back
  0xA EXT_TRIGGER, 0xE OTHERS, 0xF CONTINUED: skipped
Times are returned in us from the first event, which is how OpenEB's readers and the label tool give them.
"""

import argparse
from pathlib import Path

import numpy as np
from numba import njit


def read_words(path):
    data = Path(path).read_bytes()
    i = 0
    while data.startswith(b"%", i):
        i = data.index(b"\n", i) + 1
    n = (len(data) - i) // 2
    return np.frombuffer(data, dtype="<u2", count=n, offset=i)


@njit(cache=True)
def _decode(words):
    n = len(words)
    x = np.empty(n * 4, np.uint16)          # VECT_12 can give 12 events per word; grown below if needed
    y = np.empty(n * 4, np.uint16)
    p = np.empty(n * 4, np.uint8)
    t = np.empty(n * 4, np.int64)
    k = 0
    cur_y = 0
    base_x = 0
    pol = 0
    t_low = 0
    t_high = 0
    last_high = -1
    wraps = 0
    for w in words:
        typ = w >> 12
        if typ == 0x0:
            cur_y = w & 0x7FF
        elif typ == 0x6:
            t_low = w & 0xFFF
        elif typ == 0x8:
            h = w & 0xFFF
            if last_high >= 0 and h < last_high and last_high - h > 2048:
                wraps += 1
            last_high = h
            t_high = h
        else:
            tt = (wraps << 24) | (t_high << 12) | t_low
            if typ == 0x2:
                if k >= len(x):
                    break
                x[k] = w & 0x7FF
                y[k] = cur_y
                p[k] = (w >> 11) & 1
                t[k] = tt
                k += 1
            elif typ == 0x3:
                base_x = w & 0x7FF
                pol = (w >> 11) & 1
            elif typ == 0x4 or typ == 0x5:
                bits = 12 if typ == 0x4 else 8
                m = w & ((1 << bits) - 1)
                for i in range(bits):
                    if (m >> i) & 1:
                        if k >= len(x):
                            break
                        x[k] = base_x + i
                        y[k] = cur_y
                        p[k] = pol
                        t[k] = tt
                        k += 1
                base_x += bits
    return x[:k], y[:k], p[:k], t[:k]


def read_evt3(path):
    """-> x, y (uint16), p (uint8, 1 = ON), t (int64 us from the first event), time-sorted."""
    x, y, p, t = _decode(read_words(path))
    if len(t) and (np.diff(t) < 0).any():          # the HAL's few out-of-order timestamps (up to 4 ms)
        o = np.argsort(t, kind="stable")
        x, y, p, t = x[o], y[o], p[o], t[o]
    return x, y, p, t - (t[0] if len(t) else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path)
    ap.add_argument("--npy", type=Path, help="write the events as a structured .npy (x, y, p, t)")
    args = ap.parse_args()
    x, y, p, t = read_evt3(args.raw)
    span = t[-1] / 1e6 if len(t) else 0
    print(f"{len(t):,} events over {span:.1f} s ({len(t) / max(span, 1e-9) / 1e6:.2f} M/s); x {x.min()}-{x.max()}, "
          f"y {y.min()}-{y.max()}, ON share {p.mean():.3f}")
    if args.npy:
        ev = np.empty(len(t), [("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<i8")])
        ev["x"], ev["y"], ev["p"], ev["t"] = x, y, p, t
        np.save(args.npy, ev)


if __name__ == "__main__":
    main()
