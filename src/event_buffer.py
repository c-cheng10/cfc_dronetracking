"""The live demo's recent events, held in one set of growing arrays so that a window is a slice, not a copy.

python -m src.event_buffer      # check it against the chunk deque it replaces, and time both

Until December 3 the main loop kept a deque of chunks and, for every window, tracker step and drawn frame, joined the
chunks it needed with np.concatenate: a full copy of every event, 47 ms on a 9.85 M-event window, before any work.
EventBuffer appends each chunk once and keeps and trims whole chunks exactly as the deque did, so recent(since) holds
the same events in the same order as that concatenation, as views. A view is only valid until the next append (which
may move or reallocate the arrays); the loop uses each one within its pass.
"""

import time
from bisect import bisect_left
from collections import deque

import numpy as np

FIELDS = (np.int32, np.int32, np.int64, np.float32, np.bool_)            # x, y, t, p, kept
MIN_CAPACITY = 1 << 20


class EventBuffer:
    def __init__(self, capacity=MIN_CAPACITY):
        self.arrays = [np.empty(capacity, d) for d in FIELDS]
        self.start = self.end = 0                                           # live events are [start, end)
        self.firsts, self.lasts = deque(), deque()                          # per chunk: first index, last time

    def __len__(self):
        return self.end - self.start

    def append(self, x, y, t, p, kept):
        """Add one chunk (time-ordered, after every earlier chunk), as chunks.append did."""
        n, cap, live = len(t), len(self.arrays[0]), self.end - self.start
        need = live + n
        shrink = cap > 4 * MIN_CAPACITY and need < cap // 8                 # a burst is over: give the memory back
        if self.end + n > cap or shrink:
            size = max(MIN_CAPACITY, 2 * need) if need > cap // 2 or shrink else cap   # resize, else compact in place
            new = [np.empty(size, d) for d in FIELDS] if size != cap else self.arrays
            for a, b in zip(new, self.arrays):
                a[:live] = b[self.start:self.end]                           # numpy copes with the overlap in place
            self.arrays, shift = new, self.start
            self.firsts = deque(i - shift for i in self.firsts)
            self.start, self.end = 0, live
        for a, c in zip(self.arrays, (x, y, t, p, kept)):
            a[self.end:self.end + n] = c
        self.firsts.append(self.end)
        self.lasts.append(int(t[-1]))
        self.end += n

    def trim(self, before):
        """Drop the chunks whose last event is before `before`, as the deque's popleft loop did."""
        while self.lasts and self.lasts[0] < before:
            self.firsts.popleft()
            self.lasts.popleft()
        self.start = self.firsts[0] if self.firsts else self.end

    def recent(self, since):
        """[x, y, t, p, kept] of the chunks whose last event is at or after since, to the newest: the deque's
        [np.concatenate(v) for v in zip(*(c for c in chunks if c.t[-1] >= since))], as views."""
        k = bisect_left(self.lasts, since)                                  # last times rise chunk by chunk
        first = self.firsts[k] if k < len(self.firsts) else self.end
        return [a[first:self.end] for a in self.arrays]


def _check():
    """A random stream through the deque and the buffer, trimmed and queried as the live loop does: every query must
    return the same arrays. The buffer starts small, so it grows, compacts and shrinks along the way."""
    rng = np.random.default_rng(0)
    chunks, buf, t_last, queries = deque(), EventBuffer(capacity=1000), 0, 0
    joined = lambda since: [np.concatenate(v) for v in zip(*(c for c in chunks if int(c[2][-1]) >= since))]
    sizes = np.concatenate([rng.integers(1, 3000, 400), rng.integers(50_000, 400_000, 40), rng.integers(1, 2000, 2000)])
    for n in sizes:
        t = t_last + np.sort(rng.integers(0, 5000, n)).astype(np.int64)
        t_last = int(t[-1])
        c = (rng.integers(0, 640, n).astype(np.int32), rng.integers(0, 480, n).astype(np.int32), t,
             rng.integers(0, 2, n).astype(np.float32), rng.random(n) < 0.7)
        chunks.append(c)
        buf.append(*c)
        while chunks and int(chunks[0][2][-1]) < t_last - 790_000:
            chunks.popleft()
        buf.trim(t_last - 790_000)
        for since in (t_last - 33_333, t_last - 500_000, t_last - 750_000, int(chunks[0][2][0]), t_last):
            if any(int(ch[2][-1]) >= since for ch in chunks):
                assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(buf.recent(since), joined(since))), since
                queries += 1
    print(f"ok: {queries} queries over {len(sizes)} chunks ({sizes.sum() / 1e6:.1f} M events) equal the deque's; "
          f"capacity now {len(buf.arrays[0]):,}")
    n, cs = 10_000_000, 2000                                                # time: one 0.5 s window of 10 M events
    t = np.arange(n, dtype=np.int64) // 20
    cols = (np.zeros(n, np.int32), np.zeros(n, np.int32), t, np.zeros(n, np.float32), np.ones(n, bool))
    chunks, buf = deque(), EventBuffer()
    for i in range(0, n, n // cs):
        c = tuple(v[i:i + n // cs] for v in cols)
        chunks.append(c)
        buf.append(*c)
    for name, f in (("deque + concatenate", joined), ("buffer views", buf.recent)):
        s = time.perf_counter()
        f(0)
        print(f"{name:20s} {(time.perf_counter() - s) * 1e3:7.2f} ms for {n / 1e6:.0f} M events in {cs} chunks")


if __name__ == "__main__":
    _check()
