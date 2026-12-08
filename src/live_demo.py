"""Live demo: frozen finder -> time_gru (seed 0) -> 3-of-4 vote -> display tracker. Spec: docs/HANDOFF_from_chris_2026-11-28.md.

python -m src.live_demo --source live --finder cnn                       # the SilkyEvCam (Metavision SDK / OpenEB), recorded to runs/live/
python -m src.live_demo --source runs/live/X.raw --finder cnn            # a camera recording, as fast as possible, every event
python -m src.live_demo --source runs/live/X.raw --finder cnn --speed 1  # the same at real speed, behaving like the camera
python -m src.live_demo --source train/92 --finder cnn                   # a FRED *training* recording at real-time speed (labelled REPLAY)

The alarm decision is the scored pipeline, unchanged: every 0.25 s on the last 0.5 s of events, 1 box, the GRU's
seed-0 threshold, 3 alarms in the last 4 windows. The tracker only draws (default rule "fast"); it never alarms. With
the CNN it gets the newest frame's box and that frame's time, so a fast drone's box isn't pulled back to where it was
(docs/RESULTS_box_lag_2026-12-06.md).
Camera frames for the CNN are built at the sensor's own resolution (FRED's event_frame would halve them and drop
rows past 360); --cnn-upscale enlarges them when the drone is smaller than the CNN's training drones.
Real-time sources (the camera, replays with --speed > 0) are read and noise-filtered on their own thread. When the loop
falls behind it skips the stale windows and restarts the vote, so the view and the alarms stay within about one window of
real time at any event rate; the CSV counts the skipped windows. --speed 0 replays every window in order, as validated.
--denoise (src/event_kernels.py) drops spatially isolated events, mostly sensor noise and light flicker: by default only
from the view and the display tracker, so alarms are as validated; "all" also feeds the CNN and GRU filtered events (not validated).
Outputs, one <stamp> per run: runs/live/<stamp>.csv per window (line-buffered); live runs also <stamp>.raw (events) and
<stamp>.mp4 (the annotated view; --no-video to skip). At exit: processing time per window and how far results trailed real time.
--cot udp://host:port (src/cot.py) also sends each voted window's track to TAK as Cursor on Target, positioned from
--cam-lat/--cam-lon/--cam-alt-m/--cam-heading-deg/--cam-tilt-deg and a range from the box width (--drone-size-m); replays too.
With the fast tracker, a track the alarm just started or re-centred is sent at the first step that re-sizes it on its own
events (the alarm box is swept over 0.5 s and would read too close). The laptop clock must be NTP-synced with the TAK devices.
Stop with q, Esc, Ctrl-C or the window's close button so the .mp4 is finalised. Tested live on a SilkyEvCam Gen3.1
(640x480) with OpenEB 5.2: see docs/LIVE_DEMO_RESULTS_2026-11-30.md.
"""

import argparse
import csv
import json
import queue
import signal
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src import cot as cot_mod
from src import finder_cnn
from src import phase1_find as finder
from src.bench_latency import GRU, gru_score_packets
from src.data.event_packets import packets_from_events
from src.blade_detector import BladeDetector
from src.sequential import alarm_from_fit
from src.camera import device_events, open_camera, parse_biases, read_biases
from src.data.cnn_windows import load_splits
from src.data.fred_detection import FRAME_US, SCALE, event_frame
from src.event_buffer import EventBuffer
from src.event_kernels import NoiseFilter, box_events, count_frame, event_image, warm_up
from src.models.packet_models import PACKET_ARMS
from src.tracker import FAST_STEP_US, STEP_US, Tracker, bearing
from src.train.event_detector import predict as detect

OUT = Path("runs/live")
STATS = Path("runs/live_demo_count_stats.json")
DETECTOR = Path("runs/fred-detector-phase3")
BLADE_FIT = Path("runs/blade/t1.json")                                  # src/blade_detector.py fit: whole-frame threshold
BLADE_BOX_FITS = {DETECTOR: Path("runs/blade/box_t1_live.json"),        # src/blade_box.py fit: box threshold, per CNN
                  Path("runs/silky-t1/thin-detector"): Path("runs/blade/box_t1_thin.json")}
SEQUENTIAL_FITS = {DETECTOR: Path("runs/sequential/live_e18.json"),     # src/sequential.py fit (E18), per CNN
                   Path("runs/silky-t1/thin-detector"): Path("runs/sequential/thin_e18.json")}
BLADE = (255, 200, 0)                                                   # BGR: the blade detector's cell, light blue
CHUNK_US = 5_000                      # replay granularity
CALIB_S = 10                          # --finder phase1: hot-pixel calibration at startup (the scene should be empty)
SHOW_W = 960
DENOISE_US = 5_000                    # noise filter: keep an event if a neighbouring pixel fired this recently


# ---------------------------------------------------------------- sources: (x, y, t, p) chunks in time order
def fred_source(name):
    if name not in load_splits("phase3")[0]:
        raise SystemExit(f"{name} is not a Phase 3 training recording; validation and test stay closed")
    x, y, t, p = finder_cnn.load_events(name)
    edges = np.searchsorted(t, np.arange(int(t[0]), int(t[-1]) + CHUNK_US, CHUNK_US))
    for a, b in zip(edges[:-1], edges[1:]):
        yield x[a:b], y[a:b], t[a:b], p[a:b]


def pace(source, speed):
    """Hand out a recording's chunks at real time x speed, so a replay loads the pipeline the way the camera does."""
    start = t0 = None
    for x, y, t, p in source:
        if len(t):
            if start is None:
                start, t0 = time.perf_counter(), int(t[0])
            wait = (int(t[-1]) - t0) / 1e6 / speed - (time.perf_counter() - start)
            if wait > 0:
                time.sleep(wait)
        yield x, y, t, p


def metavision_source(path, device=None, raw=None):
    from metavision_core.event_io import EventsIterator
    if path:
        it = EventsIterator(input_path=path, delta_t=CHUNK_US)
    else:
        try:
            if not device.get_i_events_stream().log_raw_data(str(raw)):     # False when the file can't be opened
                raise OSError(f"cannot write {raw}")
            print(f"recording raw events to {raw}")
        except Exception as e:                                          # API differs across SDK versions
            print(f"WARNING: not recording raw events ({e}); use metavision_simple_recorder alongside")
        it = device_events(device, CHUNK_US)
    last_t = -1
    for ev in it:
        if len(ev):
            t = ev["t"].astype(np.int64)                                # HAL "NonMonotonicTimeHigh": a few events up to 4 ms out
            if (np.diff(t) < 0).any() or t[0] < last_t:                 # of order, which gave negative packet gaps -> NaN scores
                order = np.argsort(t, kind="stable")                    # sort within the chunk, then lift the few that fall
                ev, t = ev[order], np.maximum(t[order], last_t)         # before the previous chunk's end onto it
            last_t = int(t[-1])
            yield (ev["x"].astype(np.int32), ev["y"].astype(np.int32), t, ev["p"].astype(np.float32))


def record_only(source, width, height, seconds, display, stamp):
    """Read the camera and keep its .raw recording going (the HAL writes it as events are read), with an event view for
    aiming and no models: for battery power in the field. Replay the .raw later for every model output."""
    import signal as _signal
    if display:
        import cv2
    stop = []
    _signal.signal(_signal.SIGINT, lambda *_: stop.append(1))
    events, t_first, t_last, last_draw = 0, None, None, 0.0
    recent = deque()
    print(f"RECORD ONLY {stamp}: no models; Ctrl-C (or q / Esc in the view) stops")
    for x, y, t, p in source:
        if stop:
            break
        if not len(t):
            continue
        events += len(t)
        t_first = t[0] if t_first is None else t_first
        t_last = int(t[-1])
        if seconds is not None and (t_last - t_first) / 1e6 >= seconds:
            break
        if display:
            recent.append((x, y, t, p))
            while recent and recent[0][2][-1] < t_last - 33_333:
                recent.popleft()
            if time.perf_counter() - last_draw >= 1 / 30:
                last_draw = time.perf_counter()
                xs, ys, ps = (np.concatenate([c[k] for c in recent]) for k in (0, 1, 3))
                img = event_image(xs, ys, ps, width, height)
                k = SHOW_W / width
                img = cv2.resize(img, (SHOW_W, int(height * k)), interpolation=cv2.INTER_NEAREST)
                cv2.putText(img, f"RECORD ONLY {stamp} | {(t_last - t_first) / 1e6:6.1f} s | {events / 1e6:.1f} M events",
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow("cfc recorder", img)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    secs = 0 if t_first is None else (t_last - t_first) / 1e6
    print(f"recorded {secs:.1f} s, {events / 1e6:.1f} M events to {OUT / f'{stamp}.raw'}")
    print(f"replay with every model: python -m src.live_demo --source {OUT / f'{stamp}.raw'} --finder cnn --blade log")


def sensor_size(args, fred):
    if fred:
        return finder.WIDTH, finder.HEIGHT
    from metavision_core.event_io import EventsIterator
    return EventsIterator(input_path=args.source).get_size()[::-1]       # get_size() is (height, width)


def count_stats():
    """fred_stats() without the FRED events: the packet rows are the Phase 1 CSV's drone and active windows, so the
    mean/std of their log1p event counts come straight from the committed CSVs. Matches the count_mean/count_std
    saved in runs/phase3-cfc-2026-11-25 model bundles (7.447931, 2.316330) to 1e-6."""
    from src import phase1_fft as phase1
    counts = []
    for sequence in load_splits("phase3")[0]:
        with phase1.csv_path(sequence).open(newline="") as source:
            counts += [float(r["event_count"]) for r in csv.DictReader(source) if r["background_type"] in {"drone", "active"}]
    log_count = np.log1p(np.array(counts, dtype=np.float32))
    return float(log_count.mean()), float(log_count.std())


class EventStream:
    """The main loop's input: chunks (x, y, t, p, kept, arrived), where kept marks the events the noise filter passes
    and arrived is the wall time the chunk was read.

    threaded (the camera, paced replays): a thread reads and filters the source while the main loop works, and each
    pass of the loop gets everything that arrived since the last one as one chunk, so it always starts from the newest
    data. Otherwise chunks come one by one in the main thread, every event in order."""

    def __init__(self, source, width, height, denoise, threaded):
        self.source, self.denoise, self.threaded = source, denoise, threaded
        self.filter = NoiseFilter(width, height, DENOISE_US) if denoise != "off" else None
        self.events = self.kept = 0
        self.stop, self.error = threading.Event(), None
        if threaded:
            self.queue = queue.Queue()                                  # unbounded: the camera never waits for the loop
            self.thread = threading.Thread(target=self._read, daemon=True)
            self.thread.start()

    def _prepare(self, x, y, t, p):
        kept = self.filter(x, y, t) if self.filter else np.ones(len(t), bool)
        self.events += len(t)
        self.kept += int(kept.sum())
        if self.denoise == "all":
            x, y, t, p, kept = x[kept], y[kept], t[kept], p[kept], kept[kept]
        return x, y, t, p, kept, time.perf_counter()

    def _read(self):
        try:
            for chunk in self.source:
                if self.stop.is_set():
                    break
                if len(chunk[2]):
                    self.queue.put(self._prepare(*chunk))
        except Exception as e:                                          # raised again in the main thread
            self.error = e
        finally:
            self.queue.put(None)

    def __iter__(self):
        if not self.threaded:
            for chunk in self.source:
                if len(chunk[2]):
                    yield self._prepare(*chunk)
            return
        while True:
            try:
                items = [self.queue.get(timeout=0.1)]
            except queue.Empty:
                yield None                                              # nothing new: the loop can still see Ctrl-C
                continue
            while items[-1] is not None and not self.queue.empty():
                items.append(self.queue.get_nowait())
            end = items[-1] is None
            items = [c for c in items if c is not None]
            if items:
                yield (*(np.concatenate([c[k] for c in items]) for k in range(5)), items[-1][5])
            if end:
                if self.error:
                    raise self.error
                return

    def close(self):
        self.stop.set()
        if self.threaded:
            self.thread.join(timeout=2)


# ---------------------------------------------------------------- one 0.5 s window -> (box, n events, score)
class Pipeline:
    def __init__(self, finder_name, width, height, fred, cnn_upscale, cell_px, gru_dir=GRU, detector_dir=DETECTOR,
                 gru_device="cpu"):
        self.finder_name, self.width, self.height, self.fred, self.up = finder_name, width, height, fred, cnn_upscale
        gru_dir = Path(gru_dir)
        self.prm = json.loads((finder.OUT / "phase1_find_params.json").read_text()) | {"max_cands": 1}
        if cell_px:
            self.prm["cell_px"] = cell_px
        if not STATS.exists():                                          # mean/std of training log counts, once
            STATS.write_text(json.dumps(count_stats()))
        self.stats = tuple(json.loads(STATS.read_text()))
        self.gru = PACKET_ARMS["time_gru"][2](2)
        self.gru.load_state_dict(torch.load(gru_dir / "seed_0.pt", map_location="cpu"))
        self.gru.eval()
        meta = {r["seed"]: r for r in json.loads((gru_dir / "results.json").read_text())["runs"]}
        self.threshold = meta[0]["threshold"]
        if "count_mean" in meta[0]:                                     # a run that saved its count scaling uses it
            self.stats = (meta[0]["count_mean"], meta[0]["count_std"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.gru_device = gru_device                                    # the live demo passes cuda; other callers keep the CPU
        self.gru.to(self.gru_device)
        self.detector = finder_cnn.load_detector(detector_dir, 0).to(self.device) if finder_name == "cnn" else None
        self.hot = None
        self.box_t = None                                               # times of the last box's events (box FFT)
        self.display = None                                             # (box, frame end us) for the tracker, see window()

    def frame(self, x, y, p):
        if self.fred:
            return event_frame(x, y, p)                                 # exactly as validated: 640x360 from 1280x720
        return count_frame(x, y, p, self.width, self.height)            # = bincount per polarity, clipped to 255

    def window(self, x, y, t, p, w0):
        """As validated: hot pixels are masked only in Phase 1's grid; the CNN and the GRU's packets see every event.
        Also sets self.display, the box the display tracker gets: with the CNN, the best box of the newest of the 3
        frames that has one, and that frame's end time. The scored box is the best over all 3 frames, which can be up to
        333 ms old (frames end 333, 167 and 0 ms before the window does): a fast drone is far from it by then."""
        self.display = None
        if self.finder_name == "phase1":
            s = self.prm["cell_px"]
            cold = np.ones(len(x), bool) if self.hot is None else ~self.hot[y * finder.WIDTH + x]
            rows, cols = -(-self.height // s), -(-self.width // s)
            grid = np.bincount((y[cold] // s) * cols + x[cold] // s, minlength=rows * cols).reshape(rows, cols).astype(float)
            boxes, _ = finder.find_candidates(grid, self.prm)
        else:
            ends = w0 + finder.WIN_US * np.arange(1, finder_cnn.N_FRAMES + 1) // finder_cnn.N_FRAMES
            a, b = np.searchsorted(t, ends - FRAME_US), np.searchsorted(t, ends)
            frames = torch.from_numpy(np.stack([self.frame(x[u:v], y[u:v], p[u:v]) for u, v in zip(a, b)]))
            if self.up > 1:
                frames = frames.repeat_interleave(self.up, -2).repeat_interleave(self.up, -1)   # [frame, polarity, H, W]
            peaks = detect(self.detector, frames, self.device)
            with np.errstate(over="ignore"):
                probs = 1 / (1 + np.exp(-np.concatenate([q[0] for q in peaks])))
            scale = SCALE if self.fred else 1 / self.up
            boxes, _ = finder_cnn.merge(probs, np.concatenate([q[1] for q in peaks]) * scale)
            limit = [self.width, self.height, self.width, self.height]
            for (logits, frame_boxes), end in zip(peaks[::-1], ends[::-1]):     # newest frame first; topk: best first
                if len(logits) and 1 / (1 + np.exp(-float(logits[0]))) >= finder_cnn.MIN_PROB:
                    self.display = (np.minimum(frame_boxes[0] * scale, limit), int(end))
                    break
        if not len(boxes):
            self.box_t, self.display = None, None
            return None, 0, None
        box = np.minimum(boxes[0], [self.width, self.height, self.width, self.height])
        tt, pp, xn, yn, self.box_t = box_events(x, y, t, p, box, w0)     # once, for the count, the GRU and the box FFT
        pk = packets_from_events(tt, pp, xn, yn)
        return box, len(tt), float(gru_score_packets(self.gru, self.stats, pk, len(tt), self.gru_device))


# ---------------------------------------------------------------- display
RED = (0, 0, 255)                     # BGR


def tag(img, text, x, y, scale):
    """Red text on a black plate, readable over dense events."""
    import cv2
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = int(min(max(x, 0), img.shape[1] - w - 4))
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, RED, 2, cv2.LINE_AA)


class VideoRecorder:
    """The annotated view to an .mp4 on its own thread (OpenCV releases the GIL), so encoding never delays the detector.
    Paced by event time: the clip plays at real speed even when drawing falls behind, by repeating the last frame."""
    FPS = 30

    def __init__(self, path):
        self.path, self.frames = path, queue.Queue(maxsize=90)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def add(self, t_us, img):
        try:
            self.frames.put_nowait((t_us, img))
        except queue.Full:                                              # encoder behind: skip; the gap repeats a frame
            pass

    def _run(self):
        import cv2
        writer = t_first = last = None
        written = 0
        while (item := self.frames.get()) is not None:
            t_us, img = item
            if writer is None:
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, img.shape[1::-1])
                t_first = t_us
            due = (t_us - t_first) * self.FPS // 1_000_000 + 1
            while last is not None and written < due - 1:
                writer.write(last)
                written += 1
            if written < due:
                writer.write(img)
                written += 1
            last = img
        if writer is not None:
            writer.release()

    def close(self):
        self.frames.put(None)
        self.thread.join()


def draw(base, tracks, banner, bearing_fn, candidate=None, threshold=None, blade=None):
    """base: event_image() of the last 33 ms at sensor resolution. blade: (cell box, score, Hz, over threshold) of the
    last window, drawn in light blue when over threshold."""
    import cv2
    height, width = base.shape[:2]
    k = SHOW_W / width
    img = cv2.resize(base, (SHOW_W, int(height * k)), interpolation=cv2.INTER_NEAREST)
    if blade is not None and blade[0] is not None and blade[3]:
        x1, y1, x2, y2 = (np.asarray(blade[0]) * k).astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), BLADE, 2)
        cv2.putText(img, f"blade {blade[2]:.0f} Hz x{blade[1]:.0f}", (x1, max(y1 - 6, 34)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    BLADE, 1, cv2.LINE_AA)
    if candidate is not None and candidate[0] is not None:             # --show-candidates: the finder's box, every window
        box, score = candidate
        x1, y1, x2, y2 = (box * k).astype(int)
        hot = score > threshold
        cv2.rectangle(img, (x1, y1), (x2, y2), RED, 2 if hot else 1)
        tag(img, f"cand p={1 / (1 + np.exp(-score)):.2f}" + (" FIRE" if hot else ""), x1, min(y2 + 18, img.shape[0] - 4), 0.45)
    for tr in tracks:
        x1, y1, x2, y2 = (tr.box * k).astype(int)
        x1, y1, x2, y2 = x1 - 4, y1 - 4, x2 + 4, y2 + 4                # a little margin so the drone itself stays visible
        if tr.coasting:                                                 # dashed: following events, no fresh GRU alarm
            for i in range(x1, x2, 12):
                cv2.line(img, (i, y1), (min(i + 6, x2), y1), RED, 3)
                cv2.line(img, (i, y2), (min(i + 6, x2), y2), RED, 3)
            for j in range(y1, y2, 12):
                cv2.line(img, (x1, j), (x1, min(j + 6, y2)), RED, 3)
                cv2.line(img, (x2, j), (x2, min(j + 6, y2)), RED, 3)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), RED, 3)
        trail = np.array([(px * k, py * k) for _, px, py in tr.trail], np.int32)
        if len(trail) > 1:
            cv2.polylines(img, [trail], False, RED, 2)
        label = (f"DRONE #{tr.id} " + ("blade" if tr.score is None else f"p={1 / (1 + np.exp(-tr.score)):.2f}")   # score is a logit
                 + (" COASTING" if tr.coasting else ""))
        b = bearing_fn(*tr.centre)
        if b:
            label += f"  az {b[0]:+.1f}  el {b[1]:+.1f}"
        tag(img, label, x1, max(y1 - 8, 44), 0.6)
    cv2.rectangle(img, (0, 0), (SHOW_W, 26), (0, 0, 0), -1)
    cv2.putText(img, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1500, 150), daemon=True).start()
    except ImportError:
        print("\a", end="", flush=True)


# ---------------------------------------------------------------- Cursor on Target
def cot_site(args, width, height):
    return cot_mod.CameraSite(args.cam_lat, args.cam_lon, args.cam_alt_m, args.cam_heading_deg, args.cam_tilt_deg,
                              args.focal_mm, args.pitch_mm, width, height, args.drone_size_m)


def cot_settings(args, width, height):
    return {"url": args.cot, "iface": args.cot_iface, "drone_type": cot_mod.DRONE_TYPE,
            **cot_site(args, width, height).settings()}


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="live | path/to/file.raw | train/NN (FRED training recording)")
    ap.add_argument("--finder", choices=("phase1", "cnn"), default="phase1",
                    help="phase1: the application's scored pipeline; cnn: CNN boxes (then the 6069 must describe the CNN pipeline)")
    ap.add_argument("--tracker", choices=("auto", "fast", "handoff"), default="auto",
                    help="auto: fast with both finders (phase1: E15b; cnn: keeps up with a fast drone on our camera, "
                         "docs/RESULTS_box_lag_2026-12-06.md); handoff was E15b's pick for the cnn on FRED")
    ap.add_argument("--focal-mm", type=float, default=8.0, help="Computar M0814-MP2: 8 mm")
    ap.add_argument("--pitch-mm", type=float, default=0.015, help="SilkyEvCam VGA pixel pitch (check the datasheet)")
    ap.add_argument("--cnn-upscale", type=int, default=1, help="pick on our own recording, never on FRED validation")
    ap.add_argument("--gru-device", choices=("cuda", "cpu"), help="default: the CNN's device (cuda when available)")
    ap.add_argument("--cell-px", type=int, help="Phase 1 cell size override (frozen 48 was tuned at 1280 wide)")
    ap.add_argument("--speed", type=float,
                    help="replay speed; 0 = as fast as possible, every window in order (default for .raw; FRED: 1). "
                         "Above 0 a replay behaves like the camera: read on its own thread, stale windows skipped")
    ap.add_argument("--denoise", choices=("display", "all", "off"), default="display",
                    help="noise filter. display: the view and the display tracker only (alarms as validated); "
                         "all: the CNN and GRU see filtered events too (not validated); off")
    ap.add_argument("--seconds", type=float, help="stop after this much data")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--video", type=Path, help="write the annotated view to this .mp4 (live: runs/live/<stamp>.mp4 by default)")
    ap.add_argument("--no-video", action="store_true", help="live: don't record the annotated view")
    ap.add_argument("--gru", type=Path, default=GRU, help="GRU run directory (seed 0 is used), e.g. runs/silky-t1/thin-gru")
    ap.add_argument("--detector", type=Path, default=DETECTOR,
                    help="CNN run directory (seed 0 is used), e.g. runs/silky-t1/thin-detector")
    ap.add_argument("--blade", choices=("log", "alarm", "off"), default="log",
                    help="blade-frequency FFT (src/blade_detector.py, src/blade_box.py): log = record, per window, the "
                         "FFT score inside the CNN's box and the best whole-frame cell; alarm = also alarm when the box "
                         "score clears its threshold (GRU alarm OR box FFT alarm feeds the 3-of-4 vote and the tracker); "
                         "off = don't run it")
    ap.add_argument("--blade-fit", type=Path, default=BLADE_FIT, help="whole-frame threshold (src.blade_detector fit)")
    ap.add_argument("--blade-box-fit", type=Path,
                    help="box threshold (src.blade_box fit) for this --detector; default: the one fitted for it")
    ap.add_argument("--record-only", action="store_true",
                    help="live: record the .raw and the settings .json with an event view, no models, no .csv or .mp4 "
                         "(battery); replay the .raw afterwards for the models")
    ap.add_argument("--confirm", choices=("vote", "sequential"), default="vote",
                    help="vote = 3 of the last 4 windows alarmed; sequential = per-track running total of clip(GRU score - "
                         "threshold, +-4) (E18, src/sequential.py), alarm when it crosses the fitted line")
    ap.add_argument("--sequential-fit", type=Path, help="src.sequential fit for this --detector; default: the one for it")
    ap.add_argument("--bias", action="append", metavar="NAME=VALUE",
                    help="live: set a camera bias before streaming, repeatable (e.g. --bias bias_diff_on=360)")
    ap.add_argument("--iris", help="live: the lens's f-number as set on the ring, e.g. 2.8 (recorded in <stamp>.json)")
    ap.add_argument("--focus", help="live: the focus ring position, e.g. inf or 10m (recorded in <stamp>.json)")
    ap.add_argument("--snapshot", type=Path, help="save the last drawn view to this .png at exit")
    ap.add_argument("--show-candidates", action="store_true",
                    help="debug: draw the finder's box and GRU probability every window (thin red; thicker with FIRE when the GRU fires)")
    ap.add_argument("--cot", metavar="URL", help="send confirmed tracks as Cursor on Target over UDP, e.g. "
                    f"{cot_mod.DEFAULT_URL} (TAK multicast) or udp://192.168.1.20:4242; off by default")
    ap.add_argument("--cam-lat", type=float, help="--cot: camera latitude, degrees (WGS-84)")
    ap.add_argument("--cam-lon", type=float, help="--cot: camera longitude, degrees")
    ap.add_argument("--cam-alt-m", type=float, default=cot_mod.UNKNOWN,
                    help="--cot: camera height above the WGS-84 ellipsoid (hae), m. Not MSL: hae = MSL + geoid undulation "
                    "(EGM96, Ottawa about -34 m, so 70 m MSL is about 36 m hae). Default: unknown (CoT 9999999)")
    ap.add_argument("--cam-heading-deg", type=float, help="--cot: true bearing of the optical axis, degrees")
    ap.add_argument("--cam-tilt-deg", type=float, default=0.0, help="--cot: optical axis above the horizon, degrees")
    ap.add_argument("--drone-size-m", type=float, default=cot_mod.DRONE_SIZE_M,
                    help="--cot: drone width for the range estimate (DJI Mini 4K, props unfolded: 0.29)")
    ap.add_argument("--cot-iface", metavar="IP", help="--cot multicast: local IPv4 address of the interface to send on "
                    "(default: the default route's, which may not be the TAK LAN)")
    args = ap.parse_args()
    if args.cot:
        missing = [f for f in ("cam_lat", "cam_lon", "cam_heading_deg") if getattr(args, f) is None]
        if missing:
            ap.error("--cot needs " + ", ".join("--" + f.replace("_", "-") for f in missing))
        try:
            cot_mod.parse_url(args.cot)
        except ValueError as e:
            ap.error(str(e))
        if args.source.startswith(("train/", "val/", "test/")):
            ap.error("--cot needs a camera or a camera recording (FRED has no camera geometry here)")
        if args.record_only:
            ap.error("--cot does nothing with --record-only (no detection runs)")
        if args.cam_alt_m >= cot_mod.UNKNOWN:
            print("CoT: --cam-alt-m not given, so heights are sent as unknown (TAK puts tracks on the ground)")

    fred = args.source.startswith(("train/", "val/", "test/"))
    live = args.source == "live"
    speed = args.speed if args.speed is not None else (1.0 if fred else 0.0)
    threaded = live or speed > 0                                        # real time: read on a thread, skip stale windows
    rate = speed if speed > 0 else 1.0                                  # event seconds per wall second
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"                           # one name for the run's .raw, .csv and .mp4
    if live and not args.video and not args.no_video:
        args.video = OUT / f"{stamp}.mp4"
    biases = parse_biases(args.bias)
    if biases and not live:
        ap.error("--bias needs --source live")
    if live:
        camera, width, height = open_camera(biases)
        settings = {"stamp": stamp, "biases": read_biases(camera), "biases_set": biases, "iris": args.iris,
                    "focus": args.focus, "finder": args.finder, "gru": str(args.gru), "detector": str(args.detector),
                    "denoise": args.denoise, "cnn_upscale": args.cnn_upscale, "blade": args.blade,
                    "record_only": args.record_only}
        if args.cot:
            settings["cot"] = cot_settings(args, width, height)
        (OUT / f"{stamp}.json").write_text(json.dumps(settings, indent=2) + "\n")   # the camera's settings for this run
        print(f"camera settings in {OUT / f'{stamp}.json'}: biases {settings['biases']}, iris {args.iris}, focus {args.focus}"
              + ("" if args.iris and args.focus else "  (pass --iris and --focus so they are recorded)"))
        source = metavision_source("", camera, OUT / f"{stamp}.raw")
    else:
        width, height = sensor_size(args, fred)
        source = fred_source(args.source) if fred else metavision_source(args.source)
        if speed > 0:
            source = pace(source, speed)
    if args.cot and not live:                                           # a replay driving TAK: its own settings file
        (OUT / f"{stamp}.json").write_text(json.dumps({"stamp": stamp, "source": args.source,
                                                       "cot": cot_settings(args, width, height)}, indent=2) + "\n")
    if args.record_only:
        if not live:
            ap.error("--record-only needs --source live")
        warm_up()                                                       # event_image is compiled
        return record_only(source, width, height, args.seconds, not args.no_display, stamp)
    warm_up()                                                           # compile the kernels before the camera starts
    mode = f"REPLAY: {args.source} (FRED)" if fred else ("LIVE" if live else f"REPLAY: {Path(args.source).name}")
    pipe = Pipeline(args.finder, width, height, fred, args.cnn_upscale, args.cell_px, args.gru, args.detector,
                    args.gru_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if fred:                                                            # as validated: mask from the whole recording
        hx, hy, ht, _ = finder_cnn.load_events(args.source)
        pipe.hot = finder.hot_pixel_mask(hx, hy, ht, pipe.prm["hot_frac"])
    blade_det, blade_last, box_threshold = None, None, None
    if args.blade != "off":
        fit = json.loads(args.blade_fit.read_text()) if args.blade_fit.is_file() else {}
        blade_det = BladeDetector(width, height, fit.get("mains_hz", 60), fit.get("threshold"))
        box_fit_path = args.blade_box_fit or BLADE_BOX_FITS.get(Path(args.detector))
        box_fit = json.loads(box_fit_path.read_text()) if box_fit_path and box_fit_path.is_file() else {}
        if box_fit and Path(box_fit["detector"] if box_fit["detector"] != "None" else DETECTOR) != Path(args.detector):
            ap.error(f"{box_fit_path} was fitted on boxes from {box_fit['detector']}, not {args.detector}")
        box_threshold = box_fit.get("threshold")
        if args.blade == "alarm" and box_threshold is None:
            ap.error(f"--blade alarm needs a box threshold for {args.detector}: run python -m src.blade_box fit")
    sequential = None
    if args.confirm == "sequential":
        if args.blade == "off":
            ap.error("--confirm sequential uses the box FFT: drop --blade off")
        seq_path = args.sequential_fit or SEQUENTIAL_FITS.get(Path(args.detector))
        if seq_path is None or not seq_path.is_file():
            ap.error(f"no sequential fit for {args.detector}: run python -m src.sequential fit")
        seq_fit = json.loads(seq_path.read_text())
        if Path(seq_fit["detector"] if seq_fit["detector"] != "None" else DETECTOR) != Path(args.detector) or \
                Path(seq_fit["gru"] if seq_fit["gru"] != "None" else GRU) != Path(args.gru):
            ap.error(f"{seq_path} was fitted for {seq_fit['detector']} and {seq_fit['gru']}, not {args.detector} and {args.gru}")
        sequential = alarm_from_fit(seq_fit, pipe.threshold)
    if args.tracker == "auto":
        args.tracker = "fast"
    tracker = Tracker(args.tracker)
    step_us = FAST_STEP_US if args.tracker == "fast" else STEP_US
    bearing_fn = (lambda cx, cy: None) if fred else (lambda cx, cy: bearing(cx, cy, width, height, args.focal_mm, args.pitch_mm))
    cot, cot_pending = None, {}                                         # pending: track id -> score, sent after a re-size
    if args.cot:
        cot = cot_mod.CotSender(args.cot, cot_site(args, width, height), stamp, iface=args.cot_iface)
        if not threaded:
            print("CoT: replaying faster than real time (--speed 0); the per-track rate limit is in wall time, so most "
                  "track events are dropped. Use --speed 1 to drive TAK as the camera would")
        print(f"CoT to {args.cot}: camera {args.cam_lat:.6f}, {args.cam_lon:.6f}, heading {args.cam_heading_deg:.1f} deg; "
              f"settings in {OUT / f'{stamp}.json'}")
    draw_frames = not args.no_display or args.video or args.snapshot
    if draw_frames:
        import cv2
    log_path = OUT / f"{stamp}.csv"
    log_file = open(log_path, "w", newline="", buffering=1)             # line-buffered: readable while running
    log = csv.writer(log_file)
    log.writerow(["wall_s", "window_start_us", "x1", "y1", "x2", "y2", "n_events", "score", "alarm", "voted", "track_id",
                  "coasting", "ms", "lag_ms", "skipped", "blade_score", "blade_hz", "blade_x1", "blade_y1", "blade_alarm",
                  "gru_alarm", "box_fft", "box_fft_hz", "box_fft_alarm", "evidence", "track_total"])
    print(f"{mode} | finder {args.finder} | tracker {args.tracker} | {width}x{height} | GRU threshold {pipe.threshold:.3f} | "
          f"{pipe.device} | denoise {args.denoise}" + (" | real time, stale windows skipped" if threaded else " | every window"))

    events, fired, known = EventBuffer(), deque(maxlen=4), set()
    t0 = next_win = next_step = None
    offset = np.inf                                                     # min(arrival - event time): real time, for the lag
    calib, calibrating = [], not fred and args.finder == "phase1"       # only Phase 1's grid uses the hot-pixel mask
    ms, steps_ms, lags, skipped, last_draw, last_draw_t, img = [], [], [], 0, 0.0, 0, None
    candidate, on_top = None, False
    recorder = VideoRecorder(args.video) if args.video else None
    if recorder:
        print(f"recording the annotated view to {args.video}")
    stop = []                                                           # Ctrl-C ends the loop cleanly, so the .mp4 is finalised
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    stream = EventStream(source, width, height, args.denoise, threaded)  # starts reading (the camera starts streaming)
    wall0 = time.perf_counter()
    for chunk in stream:
        if stop:
            break
        if chunk is None:
            continue
        x, y, t, p, kept, arrived = chunk
        if t0 is None:
            t0 = int(t[0])
            next_win, next_step = t0 + finder.WIN_US, t0 + step_us
        now = int(t[-1])
        offset = min(offset, arrived - now / 1e6 / rate)
        if calibrating:                                                 # live: hot pixels from the first CALIB_S
            calib.append((x, y, t))
            if now - t0 < CALIB_S * 1e6:
                continue
            cx, cy, ct = (np.concatenate(v) for v in zip(*calib))
            pipe.hot = finder.hot_pixel_mask(cx, cy, ct - t0, pipe.prm["hot_frac"])
            print(f"hot-pixel calibration: {int(pipe.hot.sum())} pixels masked")
            calibrating, calib = False, []
            t0, next_win, next_step = now, now + finder.WIN_US, now + step_us
            continue
        events.append(x, y, t, p, kept)
        events.trim(now - finder.WIN_US - finder.HOP_US - STEP_US)      # a batch can end up to one hop past the window
        if args.seconds and now - t0 > args.seconds * 1e6:
            break
        recent = events.recent                                          # views of the chunks since a time, not copies
        if threaded and next_step + step_us <= now:                     # behind: one step on the newest events; the
            next_step += (now - next_step) // step_us * step_us         # filter predicts across the gap
        while next_step <= now:
            ex, ey, et, ep, ek = recent(next_step - STEP_US)
            i0, i1 = np.searchsorted(et, [next_step - STEP_US, next_step])
            s0 = time.perf_counter()
            keep = ek[i0:i1]                                            # the display tracker sees filtered events
            tracker.step(next_step, ex[i0:i1][keep], ey[i0:i1][keep])
            steps_ms.append((time.perf_counter() - s0) * 1e3)
            if cot_pending:                                             # now sized on 33 ms of its own events
                live_ids = {k.id for k in tracker.tracks}
                for k in tracker.tracks:
                    if k.id in cot_pending and not k.snap:
                        cot.track(k.id, *k.centre, float(k.size[0]), cot_pending.pop(k.id))
                for i in [i for i in cot_pending if i not in live_ids]:
                    del cot_pending[i]
            next_step += step_us
        skip = 0
        if threaded and next_win + finder.HOP_US <= now:                # behind: drop the stale windows and run the
            skip = (now - next_win) // finder.HOP_US                    # newest; the vote needs consecutive windows
            next_win += skip * finder.HOP_US
            skipped += skip
            fired.clear()
        while next_win <= now:
            w0 = next_win - finder.WIN_US
            ex, ey, et, ep, _ = recent(w0)
            i0, i1 = np.searchsorted(et, [w0, next_win])
            s0 = time.perf_counter()
            box, n, score = pipe.window(ex[i0:i1], ey[i0:i1], et[i0:i1], ep[i0:i1], w0)
            candidate = (box, score) if args.show_candidates and score is not None else None
            gru_alarm = score is not None and score > pipe.threshold
            b_box, b_score, b_hz, b_alarm = None, None, None, False
            f_score, f_hz, f_alarm = None, None, False
            if blade_det is not None:                                   # every event, as validated
                b_box, b_score, b_hz, _ = blade_det.window(ex[i0:i1], ey[i0:i1], et[i0:i1], w0)
                b_alarm = b_box is not None and blade_det.alarm(b_score)
                blade_last = (b_box, b_score, b_hz, b_alarm)
                if box is not None:                                     # the FFT inside the CNN's box
                    f_score, f_hz, _ = blade_det.box_score_times(pipe.box_t, w0)   # the box's events, selected once
                    f_alarm = box_threshold is not None and f_score > box_threshold
            alarm = gru_alarm or (args.blade == "alarm" and f_alarm)
            fired.append(alarm)
            ev_e = ev_s = None
            if sequential is not None:                                  # per-track evidence total replaces the vote
                ev_e, ev_s, voted = sequential.update(box, score, f_score)    # 0.0 under 100 events, as fitted
                alarm = voted
            else:
                voted = alarm and sum(fired) >= 3
            show_box, show_t = pipe.display if pipe.display is not None else (box, None)   # the newest sighting
            track = tracker.alarm(next_win, show_box, score if gru_alarm else None, show_t) if voted else None
            done = time.perf_counter()
            ms.append((done - s0) * 1e3)                                # real time: how long after the window ended
            lags.append((done - offset - next_win / 1e6 / rate if threaded else done - arrived) * 1e3)
            if cot is not None:
                cot.tick()                                              # the camera's own position every 10 s
                cot.end_lost([k.id for k in tracker.tracks])            # dropped tracks: removed from TAK now
                if track is not None and track.snap:                    # size is the 0.5 s swept alarm box: wait for
                    cot_pending[track.id] = score                       # the next step's event-spread size
                elif track is not None:                                 # range from the width (prop to prop)
                    cot_pending.pop(track.id, None)
                    cot.track(track.id, *track.centre, float(track.size[0]), score)
            if track is not None and track.id not in known:
                known.add(track.id)
                beep()
            log.writerow([f"{done - wall0:.3f}", w0, *(np.round(box, 1) if box is not None else [""] * 4), n,
                          "" if score is None else f"{score:.4f}", int(alarm), int(voted),
                          track.id if track else "", int(track.coasting) if track else "", f"{ms[-1]:.1f}", f"{lags[-1]:.1f}", skip,
                          "" if b_score is None else f"{b_score:.2f}", "" if b_hz is None else f"{b_hz:.0f}",
                          *(b_box[:2] if b_box is not None else ["", ""]), int(b_alarm), int(gru_alarm),
                          "" if f_score is None else f"{f_score:.2f}", "" if f_hz is None else f"{f_hz:.0f}", int(f_alarm),
                          "" if ev_e is None else f"{ev_e:.2f}", "" if ev_s is None else f"{ev_s:.2f}"])
            skip = 0
            next_win += finder.HOP_US
        due = (time.perf_counter() - last_draw >= 1 / 30) if threaded else (now - last_draw_t >= 33_333)
        if draw_frames and due:                                         # 30 fps of wall time in real time, else of event time
            last_draw, last_draw_t = time.perf_counter(), now
            ex, ey, et, ep, ek = recent(now - STEP_US)
            i0 = np.searchsorted(et, now - STEP_US)
            keep = ek[i0:]
            base = event_image(ex[i0:][keep], ey[i0:][keep], ep[i0:][keep], width, height)
            p95 = np.percentile(ms[-40:], 95) if ms else 0
            banner = (f"{mode} | {args.finder} | {(now - t0) / 1e6:6.1f} s | window p95 {p95:4.0f} ms"
                      f" | lag {lags[-1] if lags else 0:5.0f} ms" + (f" | skipped {skipped}" if threaded else "")
                      + f" | tracks {len(tracker.tracks)}")
            img = draw(base, tracker.tracks, banner, bearing_fn, candidate, pipe.threshold, blade_last)
            if recorder:
                recorder.add(now, img)
            if not args.no_display:
                cv2.imshow("cfc drone tracker", img)
                if not on_top:                                          # else it can open behind the terminal
                    cv2.setWindowProperty("cfc drone tracker", cv2.WND_PROP_TOPMOST, 1)
                    on_top = True
                if cv2.waitKey(1) & 0xFF in (27, ord("q")) or cv2.getWindowProperty("cfc drone tracker", cv2.WND_PROP_VISIBLE) < 1:
                    break                                               # q, Esc, or the window's close button
    stream.close()
    if cot is not None:
        cot.close()                                                     # ends the tracks still shown
        print(f"CoT: {cot.sent} events sent ({cot.ended} track ends), {cot.dropped} rate-limited, {cot.errors} errors")
    if recorder:
        recorder.close()
        print(f"video {args.video}")
    log_file.close()
    if args.snapshot and img is not None:
        cv2.imwrite(str(args.snapshot), img)
    if ms:
        print(f"windows {len(ms)}: mean {np.mean(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms (budget 250); "
              f"lag p95 {np.percentile(lags, 95):.0f} ms, max {np.max(lags):.0f} ms; skipped {skipped}; "
              f"tracker step p95 {np.percentile(steps_ms, 95):.2f} ms; tracks confirmed {len(known)}; log {log_path}")
    if stream.events and args.denoise != "off":
        print(f"noise filter kept {stream.kept / stream.events:.1%} of {stream.events / 1e6:.1f} M events")


if __name__ == "__main__":
    main()
