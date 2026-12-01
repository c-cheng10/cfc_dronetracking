"""Plan E17 step 1: per-frame CNN detections on the Phase 3 validation recordings (docs/HANDOFF_tracker_redesign_2026-11-30.md).

python -m src.frame_detections                    # all validation recordings, detector seeds 0-4
python -m src.frame_detections --check-only       # only the self-check against finder_cnn.window_proposals

- Frames: one per FRAME_STEP_US (33,333 us), ending at k * FRAME_STEP_US, each holding the events in
  [end - FRAME_US, end), built with event_frame(), exactly as finder_cnn.window_proposals builds them.
- Detections: the detector's top peaks per frame, kept if sigmoid(logit) >= finder_cnn.MIN_PROB, boxes x SCALE in
  full-resolution pixels. No merge.
- Output: runs/frame-detections/val_seed{N}.npz, one per detector seed, one row per detection:
  recording (index into names), frame_end_us, frame_index (k), prob, box (n x 4), plus names and n_frames per recording.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from src import finder_cnn
from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.fred_detection import FRAME_US, SCALE, event_frame
from src.train.cnn import SEEDS
from src.train.event_detector import predict

FRAME_STEP_US = 33_333
DETECTOR = Path("runs/fred-detector-phase3")
OUT = Path("runs/frame-detections")
FRAMES_PER_BATCH = 64


def frames_at(ev, ends):
    """(n, 2, H, W) uint8 frames of the events in [end - FRAME_US, end) for each end."""
    x, y, t, p = ev
    i0, i1 = np.searchsorted(t, ends - FRAME_US), np.searchsorted(t, ends)
    return torch.from_numpy(np.stack([event_frame(x[a:b], y[a:b], p[a:b]) for a, b in zip(i0, i1)]))


def detections(frames, model, device="cpu"):
    """Per frame: (probs, full-resolution boxes) of the peaks with probability >= MIN_PROB, best first."""
    out = []
    for conf, boxes in predict(model, frames, device):
        with np.errstate(over="ignore"):                       # -inf padding becomes probability 0
            probs = 1 / (1 + np.exp(-conf))
        keep = probs >= finder_cnn.MIN_PROB
        out.append((probs[keep], boxes[keep] * SCALE))
    return out


def check(name, model, device="cpu", n_windows=20):
    """Frames at a window's 1/3, 2/3, 3/3 points reproduce window_proposals' pre-merge boxes within 0.01 px."""
    ev = finder_cnn.load_events(name)
    raw = []
    finder_cnn.window_proposals(ev, model, device, raw=raw)
    picks = np.linspace(0, len(raw) - 1, n_windows).astype(int)
    for w in picks:
        ends, frame, probs, boxes, _ = raw[w]
        got = detections(frames_at(ev, ends), model, device)
        for f in range(finder_cnn.N_FRAMES):
            sel = (frame == f) & (probs >= finder_cnn.MIN_PROB)
            want_p, want_b = probs[sel], boxes[sel]
            order = np.argsort(-want_p, kind="stable")
            gp, gb = got[f]
            assert len(gp) == len(want_p), (name, w, f, len(gp), len(want_p))
            assert np.allclose(gp, want_p[order], atol=1e-6), (name, w, f)
            assert np.all(np.abs(gb - want_b[order]) <= 0.01), (name, w, f, np.abs(gb - want_b[order]).max())
    print(f"self-check: {len(picks)} windows of {name} match window_proposals (pre-merge) within 0.01 px", flush=True)


def run(names, models, device="cpu"):
    store = {s: {"recording": [], "frame_end_us": [], "frame_index": [], "prob": [], "box": []} for s in models}
    n_frames = []
    for r, name in enumerate(names):
        started = time.perf_counter()
        ev = finder_cnn.load_events(name)
        ks = np.arange(1, int(ev[2][-1]) // FRAME_STEP_US + 1)
        n_frames.append(len(ks))
        for chunk in np.array_split(ks, max(1, -(-len(ks) // FRAMES_PER_BATCH))):
            ends = chunk * FRAME_STEP_US
            frames = frames_at(ev, ends)
            for s, model in models.items():
                for k, end, (probs, boxes) in zip(chunk, ends, detections(frames, model, device)):
                    st = store[s]
                    st["recording"].append(np.full(len(probs), r, np.int16))
                    st["frame_end_us"].append(np.full(len(probs), end, np.int64))
                    st["frame_index"].append(np.full(len(probs), k, np.int32))
                    st["prob"].append(probs.astype(np.float32))
                    st["box"].append(boxes.astype(np.float32).reshape(-1, 4))
        print(f"{name}: {len(ks)} frames x {len(models)} seeds in {time.perf_counter() - started:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for s, st in store.items():
        path = OUT / f"val_seed{s}.npz"
        np.savez_compressed(path, names=np.array(names), n_frames=np.array(n_frames),
                            frame_step_us=FRAME_STEP_US, frame_us=FRAME_US,
                            **{k: np.concatenate(v) for k, v in st.items()})
        print(f"wrote {path}", flush=True)


def load(seed, out=OUT):
    """{recording name: (frame_index, prob, box)} for one detector seed, rows sorted by frame then probability."""
    with np.load(out / f"val_seed{seed}.npz") as d:
        names, rec = list(d["names"]), d["recording"]
        return {n: (d["frame_index"][rec == r], d["prob"][rec == r], d["box"][rec == r]) for r, n in enumerate(names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    names = load_splits("phase3")[1]
    models = {s: finder_cnn.load_detector(DETECTOR, s).to(args.device) for s in SEEDS}
    with torch.inference_mode():
        check(names[0], models[SEEDS[0]], args.device)
        if not args.check_only:
            if any((OUT / f"val_seed{s}.npz").exists() for s in SEEDS):
                raise FileExistsError(f"{OUT} already holds detections")
            run(names, models, args.device)


if __name__ == "__main__":
    main()
