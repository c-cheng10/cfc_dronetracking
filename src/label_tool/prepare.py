"""Inputs for the labelling tool: the event recording as arrays, and the phone video re-encoded for a browser.

python -m src.label_tool.prepare --video C:/Users/maxsi/Downloads/IMG_2779.MOV     # transcode only (slow: ~15 min)
python -m src.label_tool.prepare --raw runs/live/20261204-151756.raw               # event cache only

Events: every event of the .raw, sorted by time (the camera writes a few up to 4 ms out of order), with t in us from
the original recording's first event, the time the replays, their banner and the cut lists use. A cut .raw
(src/cut_recording.py) keeps the original timestamps, so its origin is the cut record's first_event_us. Cached as
runs/label/<raw stem>_events.npy in FRED's converted dtype (x, y uint16; p uint8; t uint32 us), which is also what the
export writes to Event/events.npy.

Video: an iPhone .MOV is HEVC (4K, 60 fps), which browsers seek slowly or not at all. It is re-encoded to H.264 at
1080p and a constant 30 fps with Windows' own encoder (OpenCV's Media Foundation writer; no ffmpeg on this laptop):
each output frame k is the source frame nearest k/30 s, so the output's time is the source's time to within 8 ms.
The phone's clock time of the first frame comes from the file's com.apple.quicktime.creationdate.
"""

import argparse
import datetime
import json
import re
import struct
import threading
import queue
import time
from pathlib import Path

import numpy as np

OUT = Path("runs/label")
EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("p", "u1"), ("t", "<u4")])   # = src.data.ecf_convert.OUT_DTYPE
VIDEO_FPS = 30
VIDEO_HEIGHT = 1080


# --------------------------------------------------------------------------- events
def cut_record(raw):
    """The cut record of a <stamp>_cut.raw (from <stamp>_cut.json), else None."""
    j = Path(raw).with_suffix(".json")
    if j.exists():
        return json.loads(j.read_text()).get("cut")
    return None


def events_path(raw):
    return OUT / f"{Path(raw).stem}_events.npy"


def load_events(raw, rebuild=False):
    """Structured array (EVENT_DTYPE) of every event, t in us from the original recording's first event, and the
    sensor size. Cached; see the module docstring."""
    from metavision_core.event_io import EventsIterator
    raw = Path(raw)
    height, width = EventsIterator(str(raw)).get_size()
    cache = events_path(raw)
    if cache.exists() and not rebuild and cache.stat().st_mtime > raw.stat().st_mtime:
        return np.load(cache, mmap_mode="r"), width, height
    t0 = time.time()
    xs, ys, ps, ts = [], [], [], []
    for ev in EventsIterator(str(raw), delta_t=1_000_000):
        if len(ev):
            xs.append(ev["x"].astype(np.uint16)); ys.append(ev["y"].astype(np.uint16))
            ps.append(ev["p"].astype(np.uint8)); ts.append(ev["t"].astype(np.int64))
    t = np.concatenate(ts)
    order = np.argsort(t, kind="stable")
    cut = cut_record(raw)
    origin = int(cut["first_event_us"]) if cut else int(t[order[0]])
    t = t[order] - origin
    if t[0] < 0 or t[-1] >= 2 ** 32:
        raise ValueError(f"times out of range for uint32: {t[0]}..{t[-1]}")
    out = np.empty(len(t), EVENT_DTYPE)
    out["t"] = t
    out["x"] = np.concatenate(xs)[order]
    out["y"] = np.concatenate(ys)[order]
    out["p"] = np.concatenate(ps)[order]
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npy")
    np.save(tmp, out)
    tmp.replace(cache)
    print(f"events: {len(out):,} from {raw.name} in {time.time() - t0:.0f} s -> {cache}")
    return np.load(cache, mmap_mode="r"), width, height


# --------------------------------------------------------------------------- video
def _atoms(fh, start, end, depth=0):
    pos = start
    while pos < end - 8:
        fh.seek(pos)
        size, kind = struct.unpack(">I4s", fh.read(8))
        hdr = 8
        if size == 1:
            size, hdr = struct.unpack(">Q", fh.read(8))[0], 16
        elif size == 0:
            size = end - pos
        yield depth, kind.decode("latin1"), pos, size, hdr
        if kind in (b"moov", b"udta"):
            yield from _atoms(fh, pos + hdr, pos + size, depth + 1)
        pos += size


def creation_time(path):
    """The phone's clock time of the first frame, as ISO 8601 with its UTC offset, or None. Apple's creationdate
    (local time and offset) if present, else the movie header's creation time (UTC, shown in this laptop's zone)."""
    with open(path, "rb") as fh:
        size = Path(path).stat().st_size
        mvhd = None
        for depth, kind, pos, n, hdr in _atoms(fh, 0, size):
            if kind == "meta" and depth == 1:
                fh.seek(pos)
                m = re.search(rb"20\d\d-\d\d-\d\dT\d\d:\d\d:\d\d[-+]\d{4}", fh.read(min(n, 1 << 16)))
                if m:
                    return datetime.datetime.strptime(m.group().decode(), "%Y-%m-%dT%H:%M:%S%z").isoformat()
            if kind == "mvhd":
                fh.seek(pos + hdr)
                version = fh.read(4)[0]
                created = struct.unpack(">I", fh.read(4))[0] if version == 0 else struct.unpack(">Q", fh.read(8))[0]
                mvhd = datetime.datetime(1904, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(seconds=created)
        return mvhd.astimezone().isoformat() if mvhd else None


def video_paths(video):
    stem = Path(video).stem
    return OUT / f"{stem}_{VIDEO_HEIGHT}p{VIDEO_FPS}.mp4", OUT / f"{stem}_{VIDEO_HEIGHT}p{VIDEO_FPS}.json"


def transcode(video, fps=VIDEO_FPS, height=VIDEO_HEIGHT):
    """Re-encode to H.264 (see the module docstring). Writes <stem>_1080p30.mp4 and a .json beside it with the
    source, its clock start, and the output's frame count and size."""
    import cv2
    dst, meta_path = video_paths(video)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_src, h_src = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    h_out = min(height, h_src)
    w_out = int(round(w_src * h_out / h_src / 2)) * 2
    tmp = dst.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, (w_out, h_out))
    if not writer.isOpened():
        raise RuntimeError("Media Foundation H.264 writer did not open")

    jobs = queue.Queue(maxsize=8)

    def write_loop():
        while (item := jobs.get()) is not None:
            frame, copies = item
            small = cv2.resize(frame, (w_out, h_out), interpolation=cv2.INTER_AREA)
            for _ in range(copies):
                writer.write(small)

    worker = threading.Thread(target=write_loop)
    worker.start()
    half = 0.5 / src_fps
    k = i = written = 0
    last_ts = -1.0
    t_start = time.time()
    while cap.grab():
        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if ts <= last_ts:                       # no usable timestamp: count frames instead
            ts = i / src_fps
        last_ts = ts
        copies = 0
        while k / fps <= ts + half:             # output slots this frame is nearest to (more than one if frames are missing)
            k += 1
            copies += 1
        if copies:
            ok, frame = cap.retrieve()
            if ok:
                jobs.put((frame, copies))
                written += copies
        i += 1
        if i % 1800 == 0:
            el = time.time() - t_start
            print(f"  {i}/{n_src} source frames, {written} written, {el:.0f} s, ~{el / i * (n_src - i):.0f} s left", flush=True)
    jobs.put(None)
    worker.join()
    writer.release()
    cap.release()
    tmp.replace(dst)
    meta = {"source": str(Path(video).resolve()), "source_fps": src_fps, "source_frames": i,
            "source_size": [w_src, h_src], "duration_s": round(i / src_fps, 3),
            "creation_time": creation_time(video), "file": dst.name, "fps": fps, "frames": written,
            "size": [w_out, h_out], "timing": f"output frame k = source frame nearest k/{fps} s"}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"video: {written} frames {w_out}x{h_out} in {time.time() - t_start:.0f} s -> {dst}")
    return dst, meta


def ensure_video(video):
    dst, meta_path = video_paths(video)
    if dst.exists() and meta_path.exists():
        return dst, json.loads(meta_path.read_text())
    return transcode(video)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    if args.raw:
        ev, w, h = load_events(args.raw, args.rebuild)
        print(f"{len(ev):,} events, {w}x{h}, {ev['t'][-1] / 1e6:.1f} s")
    if args.video:
        if args.rebuild:
            for p in video_paths(args.video):
                p.unlink(missing_ok=True)
        ensure_video(args.video)


if __name__ == "__main__":
    main()
