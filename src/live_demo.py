"""Live demo: frozen finder -> time_gru (seed 0) -> 3-of-4 vote -> display tracker. Spec: docs/HANDOFF_from_chris_2026-11-28.md.

python -m src.live_demo --source live --finder cnn             # the SilkyEvCam (Metavision SDK / OpenEB), recorded to runs/live/
python -m src.live_demo --source runs/live/X.raw --finder cnn  # a camera recording
python -m src.live_demo --source train/92 --finder cnn         # a FRED *training* recording at real-time speed (labelled REPLAY)

The alarm decision is the scored pipeline, unchanged: every 0.25 s on the last 0.5 s of events, 1 box, the GRU's
seed-0 threshold, 3 alarms in the last 4 windows. The tracker only draws; it never alarms. Default ("auto"): the best
measured display per finder, which is "detect" with phase1 (plan E17, docs/RESULTS_tracker_redesign.md) and "handoff"
with cnn (E15b; "detect" failed E17's off-drone rule there). "detect" runs the CNN detector (seed 0) on every 33 ms frame,
or every --detect-every frames when the machine is too slow (default 2 on CPU, 1 on CUDA).
Camera frames for the CNN are built at the sensor's own resolution (FRED's event_frame would halve them and drop
rows past 360); --cnn-upscale enlarges them when the drone is smaller than the CNN's training drones.
Logs: runs/live/<stamp>.csv per window; at exit, processing time per window and the lag behind the data.
"""

import argparse
import csv
import json
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src import finder_cnn
from src import phase1_find as finder
from src.bench_latency import GRU, gru_score
from src.data.cnn_windows import load_splits
from src.data.fred_detection import FRAME_US, SCALE, event_frame
from src.models.packet_models import PACKET_ARMS
from src.tracker import FAST_STEP_US, STEP_US, Tracker, bearing
from src.tracker_detect import FALLBACK_ID_OFFSET, DetectDisplay, KTrack
from src.train.event_detector import predict as detect

OUT = Path("runs/live")
STATS = Path("runs/live_demo_count_stats.json")
CHUNK_US = 5_000                      # replay granularity
CALIB_S = 10                          # hot-pixel calibration at startup (the scene should be empty)
SHOW_W = 960


# ---------------------------------------------------------------- sources: (x, y, t, p) chunks in time order
def fred_source(name, speed):
    if name not in load_splits("phase3")[0]:
        raise SystemExit(f"{name} is not a Phase 3 training recording; validation and test stay closed")
    x, y, t, p = finder_cnn.load_events(name)
    start, t0 = time.perf_counter(), int(t[0])
    edges = np.searchsorted(t, np.arange(t0, int(t[-1]) + CHUNK_US, CHUNK_US))
    for a, b in zip(edges[:-1], edges[1:]):
        if speed > 0:
            wait = (int(t[b - 1]) - t0) / 1e6 / speed - (time.perf_counter() - start) if b > a else 0
            if wait > 0:
                time.sleep(wait)
        yield x[a:b], y[a:b], t[a:b], p[a:b]


def metavision_source(path):
    from metavision_core.event_io import EventsIterator                 # untested here: no camera on Chris's laptop
    if path:
        it = EventsIterator(input_path=path, delta_t=CHUNK_US)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        raw = OUT / f"{datetime.now():%Y%m%d-%H%M%S}.raw"
        try:
            from metavision_core.event_io.raw_reader import initiate_device
            device = initiate_device("")
            device.get_i_events_stream().log_raw_data(str(raw))
            it = EventsIterator.from_device(device, delta_t=CHUNK_US)
            print(f"recording raw events to {raw}")
        except Exception as e:                                          # API differs across SDK versions
            print(f"WARNING: not recording raw events ({e}); use metavision_simple_recorder alongside")
            it = EventsIterator(input_path="", delta_t=CHUNK_US)
    for ev in it:
        if len(ev):
            yield (ev["x"].astype(np.int32), ev["y"].astype(np.int32), ev["t"].astype(np.int64), ev["p"].astype(np.float32))


def sensor_size(args, fred):
    if fred:
        return finder.WIDTH, finder.HEIGHT
    from metavision_core.event_io import EventsIterator
    if args.source != "live":
        return EventsIterator(input_path=args.source).get_size()[::-1]   # get_size() is (height, width)
    return args.width, args.height


# ---------------------------------------------------------------- one 0.5 s window -> (box, n events, score)
class Pipeline:
    def __init__(self, finder_name, width, height, fred, cnn_upscale, cell_px):
        self.finder_name, self.width, self.height, self.fred, self.up = finder_name, width, height, fred, cnn_upscale
        self.prm = json.loads((finder.OUT / "phase1_find_params.json").read_text()) | {"max_cands": 1}
        if cell_px:
            self.prm["cell_px"] = cell_px
        if not STATS.exists():                                          # mean/std of training log counts, once
            from src.finder_fusion import fred_stats
            STATS.write_text(json.dumps(fred_stats()))
        self.stats = tuple(json.loads(STATS.read_text()))
        self.gru = PACKET_ARMS["time_gru"][2](2)
        self.gru.load_state_dict(torch.load(GRU / "seed_0.pt", map_location="cpu"))
        self.gru.eval()
        meta = {r["seed"]: r for r in json.loads((GRU / "results.json").read_text())["runs"]}
        self.threshold = meta[0]["threshold"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.detector = finder_cnn.load_detector("runs/fred-detector-phase3", 0).to(self.device) if finder_name == "cnn" else None
        self.hot = None

    def detections(self, x, y, p):
        """Plan E17: the detector's peaks (prob >= MIN_PROB) on one 33 ms frame, boxes in sensor pixels. Display only."""
        if self.detector is None:
            self.detector = finder_cnn.load_detector("runs/fred-detector-phase3", 0).to(self.device)
        frame = torch.from_numpy(self.frame(x, y, p)[None])
        if self.up > 1 and not self.fred:
            frame = frame.repeat_interleave(self.up, 2).repeat_interleave(self.up, 3)
        with torch.inference_mode():
            conf, boxes = detect(self.detector, frame, self.device)[0]
        with np.errstate(over="ignore"):
            probs = 1 / (1 + np.exp(-conf))
        keep = probs >= finder_cnn.MIN_PROB
        return probs[keep], boxes[keep] * (SCALE if self.fred else 1 / self.up)

    def frame(self, x, y, p):
        if self.fred:
            return event_frame(x, y, p)                                 # exactly as validated: 640x360 from 1280x720
        valid = (x < self.width) & (y < self.height) & (p < 2)
        idx = (p[valid].astype(np.int64) * self.height + y[valid]) * self.width + x[valid]
        return np.bincount(idx, minlength=2 * self.height * self.width).reshape(2, self.height, self.width).clip(max=255).astype(np.uint8)

    def window(self, x, y, t, p, w0):
        """As validated: hot pixels are masked only in Phase 1's grid; the CNN and the GRU's packets see every event."""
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
                frames = frames.repeat_interleave(self.up, 1).repeat_interleave(self.up, 2)
            peaks = detect(self.detector, frames, self.device)
            with np.errstate(over="ignore"):
                probs = 1 / (1 + np.exp(-np.concatenate([q[0] for q in peaks])))
            scale = SCALE if self.fred else 1 / self.up
            boxes, _ = finder_cnn.merge(probs, np.concatenate([q[1] for q in peaks]) * scale)
        if not len(boxes):
            return None, 0, None
        box = np.minimum(boxes[0], [self.width, self.height, self.width, self.height])
        n = int(((x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])).sum())
        return box, n, float(gru_score(self.gru, self.stats, t, p, x, y, box, w0))


# ---------------------------------------------------------------- display
def draw(img_events, tracks, banner, width, height, bearing_fn):
    import cv2
    on, off = img_events
    img = np.full((height, width, 3), 18, np.uint8)
    img[off > 0] = (200, 120, 40)
    img[on > 0] = (235, 235, 235)
    k = SHOW_W / width
    img = cv2.resize(img, (SHOW_W, int(height * k)), interpolation=cv2.INTER_NEAREST)
    for tr in tracks:
        x1, y1, x2, y2 = (tr.box * k).astype(int)
        colour = (0, 165, 255) if tr.coasting else (60, 220, 60)
        if tr.coasting:                                                 # dashed: following events, no fresh GRU alarm
            for i in range(x1, x2, 8):
                cv2.line(img, (i, y1), (min(i + 4, x2), y1), colour, 2)
                cv2.line(img, (i, y2), (min(i + 4, x2), y2), colour, 2)
            for j in range(y1, y2, 8):
                cv2.line(img, (x1, j), (x1, min(j + 4, y2)), colour, 2)
                cv2.line(img, (x2, j), (x2, min(j + 4, y2)), colour, 2)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        trail = np.array([(px * k, py * k) for _, px, py in tr.trail], np.int32)
        if len(trail) > 1:
            cv2.polylines(img, [trail], False, colour, 1)
        label = f"#{tr.id} p={1 / (1 + np.exp(-tr.score)):.2f}" + (" COASTING" if tr.coasting else "")   # score is a logit
        b = bearing_fn(*tr.centre)
        if b:
            label += f"  az {b[0]:+.1f}  el {b[1]:+.1f}"
        cv2.putText(img, label, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (SHOW_W, 26), (0, 0, 0), -1)
    cv2.putText(img, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def beep():
    try:
        import winsound
        threading.Thread(target=winsound.Beep, args=(1500, 150), daemon=True).start()
    except ImportError:
        print("\a", end="", flush=True)


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="live | path/to/file.raw | train/NN (FRED training recording)")
    ap.add_argument("--finder", choices=("phase1", "cnn"), default="phase1",
                    help="phase1: the application's scored pipeline; cnn: CNN boxes (then the 6069 must describe the CNN pipeline)")
    ap.add_argument("--tracker", choices=("auto", "detect", "fast", "handoff"), default="auto",
                    help="auto: the best measured display per finder: detect with phase1 (E17), handoff with cnn (E15b)")
    ap.add_argument("--detect-every", type=int, help="detect tracker: run the detector every N 33 ms frames "
                    "(default 1 on CUDA, 2 on CPU, where one 640x480 frame measured 31 ms mean / 41 ms p95 in E17 step 4)")
    ap.add_argument("--focal-mm", type=float, default=8.0, help="Computar M0814-MP2: 8 mm")
    ap.add_argument("--pitch-mm", type=float, default=0.015, help="SilkyEvCam VGA pixel pitch (check the datasheet)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--cnn-upscale", type=int, default=1, help="pick on our own recording, never on FRED validation")
    ap.add_argument("--cell-px", type=int, help="Phase 1 cell size override (frozen 48 was tuned at 1280 wide)")
    ap.add_argument("--speed", type=float, default=1.0, help="FRED replay speed; 0 = as fast as possible")
    ap.add_argument("--seconds", type=float, help="stop after this much data")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--video", type=Path, help="also write the annotated view to this .mp4")
    ap.add_argument("--snapshot", type=Path, help="save the last drawn view to this .png at exit")
    args = ap.parse_args()

    fred = args.source.startswith(("train/", "val/", "test/"))
    width, height = sensor_size(args, fred)
    source = fred_source(args.source, args.speed) if fred else metavision_source("" if args.source == "live" else args.source)
    mode = f"REPLAY: {args.source} (FRED)" if fred else ("LIVE" if args.source == "live" else f"REPLAY: {Path(args.source).name}")
    pipe = Pipeline(args.finder, width, height, fred, args.cnn_upscale, args.cell_px)
    if fred:                                                            # as validated: mask from the whole recording
        hx, hy, ht, _ = finder_cnn.load_events(args.source)
        pipe.hot = finder.hot_pixel_mask(hx, hy, ht, pipe.prm["hot_frac"])
    if args.tracker == "auto":
        args.tracker = "detect" if args.finder == "phase1" else "handoff"
    detecting = args.tracker == "detect"
    tracker = DetectDisplay() if detecting else Tracker(args.tracker)
    step_us = FAST_STEP_US if args.tracker in ("fast", "detect") else STEP_US
    if detecting and args.detect_every is None:
        args.detect_every = 1 if pipe.device == "cuda" else 2
    next_frame, frame_count, det_ms, trk_ms = None, 0, [], []
    shown = lambda now: tracker.shown(now) if detecting else tracker.tracks
    bearing_fn = (lambda cx, cy: None) if fred else (lambda cx, cy: bearing(cx, cy, width, height, args.focal_mm, args.pitch_mm))
    draw_frames = not args.no_display or args.video or args.snapshot
    if draw_frames:
        import cv2
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / f"{datetime.now():%Y%m%d-%H%M%S}.csv"
    log = csv.writer(open(log_path, "w", newline=""))
    log.writerow(["wall_s", "window_start_us", "x1", "y1", "x2", "y2", "n_events", "score", "alarm", "voted", "track_id", "coasting", "ms", "lag_ms"])
    print(f"{mode} | finder {args.finder} | tracker {args.tracker}"
          + (f" (detector every {args.detect_every} frame(s), {30 / args.detect_every:.0f} Hz)" if detecting else "")
          + f" | {width}x{height} | GRU threshold {pipe.threshold:.3f} | {pipe.device}")

    chunks, fired, known = deque(), deque(maxlen=4), set()
    t0 = next_win = next_step = None
    calib, calibrating = [], not fred
    ms, steps_ms, lags, writer, last_draw, img = [], [], [], None, 0.0, None
    wall0 = time.perf_counter()
    for x, y, t, p in source:
        arrived = time.perf_counter()
        if not len(t):
            continue
        if t0 is None:
            t0 = int(t[0])
            next_win, next_step, next_frame = t0 + finder.WIN_US, t0 + step_us, t0 + STEP_US
        now = int(t[-1])
        if calibrating:                                                 # live: hot pixels from the first CALIB_S
            calib.append((x, y, t))
            if now - t0 < CALIB_S * 1e6:
                continue
            cx, cy, ct = (np.concatenate(v) for v in zip(*calib))
            pipe.hot = finder.hot_pixel_mask(cx, cy, ct - t0, pipe.prm["hot_frac"])
            print(f"hot-pixel calibration: {int(pipe.hot.sum())} pixels masked")
            calibrating, calib = False, []
            t0, next_win, next_step, next_frame = now, now + finder.WIN_US, now + step_us, now + STEP_US
            continue
        chunks.append((x, y, t, p))
        while chunks and int(chunks[0][2][-1]) < now - finder.WIN_US - STEP_US:
            chunks.popleft()
        if args.seconds and now - t0 > args.seconds * 1e6:
            break
        recent = lambda since: [np.concatenate(v) for v in zip(*(c for c in chunks if int(c[2][-1]) >= since))]
        while next_step <= now:
            ex, ey, et, ep = recent(next_step - STEP_US)
            if detecting and next_frame <= next_step:      # plan E17: the frame's detections, then the fallback step
                f0, f1 = np.searchsorted(et, [next_frame - FRAME_US, next_frame])
                s0 = time.perf_counter()
                probs, boxes = (pipe.detections(ex[f0:f1], ey[f0:f1], ep[f0:f1]) if frame_count % args.detect_every == 0
                                else (np.zeros(0), np.zeros((0, 4))))
                s1 = time.perf_counter()
                tracker.frame(next_frame, probs, boxes)
                if frame_count % args.detect_every == 0:
                    det_ms.append((s1 - s0) * 1e3)
                trk_ms.append((time.perf_counter() - s1) * 1e3)
                frame_count += 1
                next_frame += STEP_US
            i0, i1 = np.searchsorted(et, [next_step - STEP_US, next_step])
            s0 = time.perf_counter()
            (tracker.fast_step if detecting else tracker.step)(next_step, ex[i0:i1], ey[i0:i1])
            steps_ms.append((time.perf_counter() - s0) * 1e3)
            next_step += step_us
        while next_win <= now:
            w0 = next_win - finder.WIN_US
            ex, ey, et, ep = recent(w0)
            i0, i1 = np.searchsorted(et, [w0, next_win])
            s0 = time.perf_counter()
            box, n, score = pipe.window(ex[i0:i1], ey[i0:i1], et[i0:i1], ep[i0:i1], w0)
            alarm = score is not None and score > pipe.threshold
            fired.append(alarm)
            voted = alarm and sum(fired) >= 3
            track = tracker.alarm(next_win, box, score) if voted else None
            done = time.perf_counter()
            ms.append((done - s0) * 1e3)
            lags.append((done - arrived) * 1e3)
            tid = None if track is None else track.id + (0 if isinstance(track, KTrack) or not detecting else FALLBACK_ID_OFFSET)
            if tid is not None and tid not in known:
                known.add(tid)
                beep()
            log.writerow([f"{done - wall0:.3f}", w0, *(np.round(box, 1) if box is not None else [""] * 4), n,
                          "" if score is None else f"{score:.4f}", int(alarm), int(voted),
                          "" if tid is None else tid, int(getattr(track, "coasting", False)) if track else "",
                          f"{ms[-1]:.1f}", f"{lags[-1]:.1f}"])
            next_win += finder.HOP_US
        if draw_frames and (time.perf_counter() - last_draw >= 1 / 30):
            last_draw = time.perf_counter()
            ex, ey, et, ep = recent(now - STEP_US)
            i0 = np.searchsorted(et, now - STEP_US)
            frame = pipe.frame(ex[i0:], ey[i0:], ep[i0:]) if not fred else event_frame(ex[i0:], ey[i0:], ep[i0:]).repeat(2, 1).repeat(2, 2)
            p95 = np.percentile(ms[-40:], 95) if ms else 0
            banner = (f"{mode} | {args.finder} finder | {(now - t0) / 1e6:6.1f} s | window p95 {p95:5.1f} ms"
                      f" | lag {lags[-1] if lags else 0:5.0f} ms | tracks {len(shown(now))}")
            img = draw((frame[1], frame[0]), shown(now), banner, width, height, bearing_fn)
            if args.video:
                if writer is None:
                    writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), 30, img.shape[1::-1])
                writer.write(img)
            if not args.no_display:
                cv2.imshow("cfc drone tracker", img)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    if writer is not None:
        writer.release()
    if args.snapshot and img is not None:
        cv2.imwrite(str(args.snapshot), img)
    if ms:
        print(f"windows {len(ms)}: mean {np.mean(ms):.1f} ms, p95 {np.percentile(ms, 95):.1f} ms (budget 250); "
              f"lag p95 {np.percentile(lags, 95):.0f} ms; tracker step p95 {np.percentile(steps_ms, 95):.2f} ms; "
              f"tracks confirmed {len(known)}; log {log_path}")
    if det_ms:
        print(f"detect tracker: detector {len(det_ms)} frames, mean {np.mean(det_ms):.1f} ms, p95 {np.percentile(det_ms, 95):.1f} ms; "
              f"tracker update mean {np.mean(trk_ms):.2f} ms, p95 {np.percentile(trk_ms, 95):.2f} ms")


if __name__ == "__main__":
    main()
