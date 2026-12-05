"""Every frame of the re-encoded phone video as a JPEG, so the paused view shows any frame at once.

A browser seeks H.264 by decoding from the keyframe before the target. Windows' encoder puts one every 128 frames,
so every step or jump cost Chrome 0.1-0.2 s. Instead the frames are decoded once, in a background thread when the tool
starts, into one file of 720p JPEGs (the page scales them to the video's size) plus an index of their offsets (runs/label/<video>.frames.bin and .frames.idx.npy).
Frames already written are served while the rest are made; until then the page seeks the video as before.

python -m src.label_tool.frames runs/label/IMG_2779_1080p30.mp4     # build now (or let the tool do it)
"""

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

QUALITY = 80
HEIGHT = 720              # 1080p JPEGs of a detailed scene are ~500 KB (13 GB for 15 min); 720p ~210 KB


def _encode(frame):
    if frame.shape[0] > HEIGHT:
        frame = cv2.resize(frame, (round(frame.shape[1] * HEIGHT / frame.shape[0]), HEIGHT), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    return buf.tobytes() if ok else b""


class FrameStore:
    def __init__(self, mp4, n_frames, start=True):
        self.mp4, self.n = Path(mp4), int(n_frames)
        self.bin = self.mp4.with_suffix(".frames.bin")
        self.idx = self.mp4.with_suffix(".frames.idx.npy")
        self.tmp = self.mp4.with_suffix(".frames.tmp")
        self.lock = threading.Lock()
        self.offsets = [0]
        self.path = self.bin
        self.error = None
        if self.bin.exists() and self.idx.exists():
            self.offsets = np.load(self.idx).tolist()
        elif start:
            self.path = self.tmp
            threading.Thread(target=self.build, daemon=True).start()

    @property
    def ready(self):
        return len(self.offsets) - 1

    def get(self, k):
        """JPEG bytes of frame k, or None if it isn't written yet."""
        with self.lock:
            if not 0 <= k < self.ready:
                return None
            a, b, path = self.offsets[k], self.offsets[k + 1], self.path
        with open(path, "rb") as f:
            f.seek(a)
            return f.read(b - a)

    def build(self):
        t0 = time.time()
        try:
            cap = cv2.VideoCapture(str(self.mp4), cv2.CAP_FFMPEG)
            pending = deque()
            with open(self.tmp, "wb") as out, ThreadPoolExecutor(4) as pool:
                def write(job):
                    data = job.result()
                    out.write(data)
                    out.flush()
                    with self.lock:
                        self.offsets.append(self.offsets[-1] + len(data))
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    pending.append(pool.submit(_encode, frame))
                    if len(pending) >= 12:
                        write(pending.popleft())
                while pending:
                    write(pending.popleft())
            np.save(self.idx, np.array(self.offsets, np.int64))
            with self.lock:
                self.tmp.replace(self.bin)
                self.path = self.bin
            print(f"phone frames: {self.ready} JPEGs, {self.offsets[-1] / 1e9:.1f} GB in {time.time() - t0:.0f} s "
                  f"-> {self.bin}", flush=True)
        except Exception as e:                      # the page falls back to seeking the video
            self.error = f"{type(e).__name__}: {e}"
            print("phone frames failed:", self.error, flush=True)


def _check(mp4):
    """The stored frames equal the frames read straight through, JPEG-encoded the same way."""
    cap = cv2.VideoCapture(str(mp4), cv2.CAP_FFMPEG)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    store = FrameStore(mp4, n, start=False)
    if store.ready < n:
        store.build()
    for k in (0, 1, 127, 128, n // 2, n - 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        assert store.get(k) == _encode(frame), f"frame {k} differs"
    assert store.get(n) is None
    print(f"ok: {store.ready} frames stored, spot checks equal")


if __name__ == "__main__":
    import sys
    _check(sys.argv[1])
