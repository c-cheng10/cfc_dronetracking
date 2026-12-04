"""Plan E9: processing time per 0.5 s window, as the live demo would run it (events already in memory).

python -m src.bench_latency --out FILE

One Phase 3 validation recording, every window, after a 20-window warm-up. Paths timed:
- phase1: hot-pixel lookup, grid, find_candidates (1 box), packets, time_gru seed 0
- cnn_cpu / cnn_cuda: 3 event frames, detector, merge (1 box), packets, time_gru seed 0 (GRU on CPU)
- tracker: one 30 Hz Tracker.step with one track (budget 33 ms)
The live budget is 250 ms per window (one 0.25 s step).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src import finder_cnn
from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.event_packets import packets_from_events
from src.data.fred_detection import FRAME_US, SCALE, event_frame
from src.finder_fusion import fred_stats
from src.models.packet_models import PACKET_ARMS
from src.tracker import STEP_US, Tracker
from src.train.event_detector import predict as detect
from src.train.packets import batch, predict, tensors

GRU = Path("runs/phase3-2026-11-24/lr0.01/time_gru")
WARMUP = 20


def gru_score(model, stats, t, p, x, y, box, w0, device=None):
    """The GRU's score for the events in box. device: where model lives (default: read from the model); on the CPU
    this is the validated path (predict)."""
    inside = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
    tt = (t[inside] - w0) / 1000.0
    pk = packets_from_events(tt, p[inside], ((x[inside] - box[0]) / max(box[2] - box[0], 1)).astype(np.float32),
                             ((y[inside] - box[1]) / max(box[3] - box[1], 1)).astype(np.float32))
    return gru_score_packets(model, stats, pk, int(inside.sum()), device)


def gru_score_packets(model, stats, pk, n, device=None):
    """gru_score from the box's packets and event count (the live demo selects the events in compiled code)."""
    device = str(device or next(model.parameters()).device)
    store = tensors([pk], np.log1p(np.array([n], np.float32)), "time", False, stats)
    if device == "cpu":
        return predict(model, store)[0]
    with torch.no_grad():                                           # one window: predict's batching without its CPU output
        return float(model(*(v.to(device) for v in batch(store, torch.zeros(1, dtype=torch.long))))[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    name = load_splits("phase3")[1][0]
    x, y, t, p = finder_cnn.load_events(name)
    prm = json.loads((finder.OUT / "phase1_find_params.json").read_text())
    hot = finder.hot_pixel_mask(x, y, t, prm["hot_frac"])         # live: from a calibration clip, once
    stats = fred_stats()
    gru = PACKET_ARMS["time_gru"][2](2)
    gru.load_state_dict(torch.load(GRU / "seed_0.pt", map_location="cpu"))
    detectors = {"cpu": finder_cnn.load_detector("runs/fred-detector-phase3", 0)}
    if torch.cuda.is_available():
        detectors["cuda"] = finder_cnn.load_detector("runs/fred-detector-phase3", 0).to("cuda")
    s = prm["cell_px"]
    rows, cols = -(-finder.HEIGHT // s), -(-finder.WIDTH // s)
    win_starts = np.arange(0, int(t[-1]) - finder.WIN_US + 1, finder.HOP_US)
    times = {"phase1": [], **{f"cnn_{d}": [] for d in detectors}, "tracker": []}
    for w, w0 in enumerate(win_starts):
        i0, i1 = np.searchsorted(t, [w0, w0 + finder.WIN_US])
        xs, ys, ts, ps = x[i0:i1], y[i0:i1], t[i0:i1], p[i0:i1]

        start = time.perf_counter()
        cold = ~hot[ys * finder.WIDTH + xs]
        grid = np.bincount((ys[cold] // s) * cols + xs[cold] // s, minlength=rows * cols).reshape(rows, cols).astype(float)
        boxes, _ = finder.find_candidates(grid, {**prm, "max_cands": 1})
        if len(boxes):
            gru_score(gru, stats, ts, ps, xs, ys, boxes[0], w0)
        times["phase1"].append(time.perf_counter() - start)

        for device, model in detectors.items():
            start = time.perf_counter()
            ends = w0 + finder.WIN_US * np.arange(1, finder_cnn.N_FRAMES + 1) // finder_cnn.N_FRAMES
            a, b = np.searchsorted(ts, ends - FRAME_US), np.searchsorted(ts, ends)
            frames = torch.from_numpy(np.stack([event_frame(xs[u:v], ys[u:v], ps[u:v]) for u, v in zip(a, b)]))
            peaks = detect(model, frames, device)
            conf = np.concatenate([q[0] for q in peaks])
            with np.errstate(over="ignore"):
                merged, _ = finder_cnn.merge(1 / (1 + np.exp(-conf)), np.concatenate([q[1] for q in peaks]) * SCALE)
            if len(merged):
                gru_score(gru, stats, ts, ps, xs, ys, merged[0], w0)
            times[f"cnn_{device}"].append(time.perf_counter() - start)

        if len(boxes):
            tr = Tracker()
            tr.alarm(w0, boxes[0], 1.0)
            u, v = np.searchsorted(ts, [w0 + finder.WIN_US - STEP_US, w0 + finder.WIN_US])
            start = time.perf_counter()
            tr.step(w0 + STEP_US, xs[u:v], ys[u:v])
            times["tracker"].append(time.perf_counter() - start)
    report = {"recording": name, "windows": len(win_starts), "torch_threads": 4, "ms": {}}
    for key, values in times.items():
        ms = np.array(values[WARMUP:]) * 1000
        report["ms"][key] = {"mean": float(ms.mean()), "p95": float(np.percentile(ms, 95)), "max": float(ms.max()), "n": len(ms)}
        print(f"{key:9} mean {ms.mean():7.2f} ms   p95 {np.percentile(ms, 95):7.2f} ms   max {ms.max():7.2f} ms   ({len(ms)} windows)")
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
