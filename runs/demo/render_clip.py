"""Render a clip with src/live_demo.py unchanged, except: (1) the source may be a Phase 3 *validation* recording
(live_demo only opens training recordings; the challenging test split stays closed here too), (2) --start S begins the
replay at S seconds of recording time, (3) the per-window CSV goes to runs/demo/ instead of runs/live/.
Options for the application video (runs/demo/build_video.py), all optional:
  --show-w W        width of the drawn view (live_demo's default 960; 1920 gives 1920x1080 for FRED's 1280x720)
  --csv-out PATH    move the per-window CSV here when the run ends
  --frames-out PATH write, per frame of the .mp4, the event time (us) it shows, one per line
  --tracks-out PATH write, per frame of the .mp4, the tracker's tracks (JSON list of lists: id, box in sensor px,
                    coasting, GRU logit of the last confirmation, trail), so build_video.py can draw their labels
  --no-tracks       leave the tracks out of the .mp4 (build_video.py draws them from --tracks-out)
  --gru-threshold T override the GRU threshold (logit); default: live_demo's, set on FRED
  a .raw --source is read with src/evt3.py (no OpenEB needed), from --start on.
The video recorder waits for its encoder instead of dropping frames (offline render, --speed 0).
Usage: python runs/demo/render_clip.py --start S <live_demo args...>"""
import queue
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import cv2  # noqa: F401
except ImportError:                                    # no OpenCV here: Pillow + ffmpeg stand-in
    sys.path.insert(0, str(Path(__file__).resolve().parent / "cv2shim"))
from src import live_demo as ld
from src.data.cnn_windows import load_splits


def pop_opt(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


start_s = float(pop_opt("--start", 0.0))
show_w = pop_opt("--show-w")
csv_out = pop_opt("--csv-out")
frames_out = pop_opt("--frames-out")
tracks_out = pop_opt("--tracks-out")
gru_threshold = pop_opt("--gru-threshold")
no_tracks = "--no-tracks" in sys.argv
if no_tracks:
    sys.argv.remove("--no-tracks")
if show_w:
    ld.SHOW_W = int(show_w)
train, val = load_splits("phase3")
OPEN = set(train) | set(val) | {"train/36"}            # train/36: development recording, never used by the CNN or GRU


def fred_source(name):
    if name not in OPEN:
        raise SystemExit(f"{name} is in FRED's challenging test split, which stays closed")
    x, y, t, p = ld.finder_cnn.load_events(name)
    s = int(start_s * 1e6)
    edges = np.searchsorted(t, np.arange(max(s, int(t[0])), int(t[-1]) + ld.CHUNK_US, ld.CHUNK_US))
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            yield x[a:b], y[a:b], t[a:b], p[a:b]


def raw_geometry(path):
    with open(path, "rb") as f:
        for line in f:
            if not line.startswith(b"%"):
                break
            if line.startswith(b"% geometry"):
                w, h = line.split()[2].decode().split("x")
                return int(w), int(h)
    return 640, 480


def evt3_source(path, device=None, raw=None):
    """The .raw through src/evt3.py, in CHUNK_US chunks from --start; times in us from the first event (as OpenEB)."""
    from src.evt3 import read_evt3
    x, y, p, t = read_evt3(path)
    s = int(start_s * 1e6)
    edges = np.searchsorted(t, np.arange(s, int(t[-1]) + ld.CHUNK_US, ld.CHUNK_US))
    for a, b in zip(edges[:-1], edges[1:]):
        if b > a:
            yield x[a:b].astype(np.int32), y[a:b].astype(np.int32), t[a:b], p[a:b].astype(np.float32)


frame_times, frame_tracks, track_state = [], [], [[]]


def _run(self):
    """live_demo.VideoRecorder._run, logging the event time of each frame written."""
    import cv2
    writer = t_first = last = last_t = last_tracks = None
    written = 0
    while (item := self.frames.get()) is not None:
        t_us, img, tracks = item
        if writer is None:
            writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, img.shape[1::-1])
            t_first = t_us
        due = (t_us - t_first) * self.FPS // 1_000_000 + 1
        while last is not None and written < due - 1:
            writer.write(last)
            frame_times.append(last_t)
            frame_tracks.append(last_tracks)
            written += 1
        if written < due:
            writer.write(img)
            frame_times.append(t_us)
            frame_tracks.append(tracks)
            written += 1
        last, last_t, last_tracks = img, t_us, tracks
    if writer is not None:
        writer.release()


def _add(self, t_us, img):
    self.frames.put((t_us, img, track_state[0]))       # offline: wait for the encoder rather than drop a frame


_draw = ld.draw


def draw(base, tracks, *a, **k):
    """live_demo.draw, noting the tracks it was given (and leaving them out of the image with --no-tracks)."""
    track_state[0] = [[int(tr.id), [round(float(v), 2) for v in tr.box], bool(tr.coasting),
                       None if tr.score is None else float(tr.score),
                       [[round(float(px), 1), round(float(py), 1)] for _, px, py in tr.trail]] for tr in tracks]
    return _draw(base, [] if no_tracks else tracks, *a, **k)


if gru_threshold is not None:
    _init = ld.Pipeline.__init__

    def _init_threshold(self, *a, **k):
        _init(self, *a, **k)
        self.threshold = float(gru_threshold)

    ld.Pipeline.__init__ = _init_threshold
ld.draw = draw


ld.VideoRecorder._run = _run
ld.VideoRecorder.add = _add
ld.fred_source = fred_source
ld.OUT = Path("runs/demo")
src_arg = sys.argv[sys.argv.index("--source") + 1]
if src_arg.endswith(".raw"):
    try:
        import metavision_core  # noqa: F401
        if start_s:
            raise ImportError                          # --start needs the evt3 reader
    except ImportError:
        ld.metavision_source = evt3_source
        ld.sensor_size = lambda args, fred: raw_geometry(args.source) if not fred else (ld.finder.WIDTH, ld.finder.HEIGHT)
before = set(Path("runs/demo").glob("*.csv"))
ld.main()
if frames_out:
    Path(frames_out).write_text("".join(f"{t}\n" for t in frame_times))
if tracks_out:
    import json
    Path(tracks_out).write_text(json.dumps(frame_tracks, separators=(",", ":")))
if csv_out:
    new = sorted(set(Path("runs/demo").glob("*.csv")) - before, key=lambda p: p.stat().st_mtime)
    if new:
        new[-1].replace(csv_out)
        print(f"per-window CSV {csv_out}")
