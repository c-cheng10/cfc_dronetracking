"""Finder whose boxes come from the full-frame CNN detector (src/models/event_detector.py).

python -m src.finder_cnn --detector RUN_DIR --out FILE

The CNN says where; the packet GRU behind it (src/finder_gru.py --finder cnn) says what.
Fixed before any result:
- For each 0.5 s window, the detector runs on N_FRAMES 33.3 ms frames ending at 1/3, 2/3 and
  3/3 of the window (the frame length it was trained on).
- Peaks with probability >= MIN_PROB from all frames are merged greedily, highest first: a peak
  joins a proposal when its centre lies inside that proposal's box grown by MERGE_PX, and the
  proposal becomes the union of both boxes. That covers the drone's path through the window,
  like the swept boxes it is matched against.
- Proposals are ranked by their best peak; finder_gru keeps the top MAX_CANDS.
- The detector must have been trained on the Phase 3 training recordings only.

main() reports, per detector seed and for 1, 3 and 5 boxes, on the Phase 3 validation
recordings: the share of drone windows with a proposal on the drone (IoU above 0.1, the
GRU's recall ceiling) and proposals per camera-minute that hit no drone.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import finder2
from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.fred_detection import FRAME_US, SCALE, event_frame
from src.models.event_detector import EventDetector
from src.train.cnn import SEEDS
from src.train.event_detector import predict

N_FRAMES = 3
MIN_PROB = 0.1
MERGE_PX = 16          # full-resolution pixels
MAX_CANDS = 3
WINDOWS_PER_BATCH = 64


def load_detector(run_dir, seed):
    run_dir = Path(run_dir)
    split = json.loads((run_dir / "results.json").read_text()).get("split", "phase1")
    if split != "phase3":
        raise ValueError(f"{run_dir} was trained on the {split} split; Phase 3 validation would not be held out")
    model = EventDetector()
    model.load_state_dict(torch.load(run_dir / f"seed_{seed}.pt", map_location="cpu"))
    return model.eval()


def merge(probs, boxes, owners=False):
    """Greedy merge of (n,) probabilities and (n,4) full-resolution boxes -> (boxes, probs), best first.
    owners=True also returns, per input box, the rank of the merged proposal it joined (-1 below MIN_PROB)."""
    keep = probs >= MIN_PROB
    merged, best, owner = [], [], np.full(len(probs), -1)
    for i in np.flatnonzero(keep)[np.argsort(-probs[keep], kind="stable")]:
        box = boxes[i]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for k, m in enumerate(merged):
            if m[0] - MERGE_PX <= cx <= m[2] + MERGE_PX and m[1] - MERGE_PX <= cy <= m[3] + MERGE_PX:
                m[:2], m[2:] = np.minimum(m[:2], box[:2]), np.maximum(m[2:], box[2:])
                owner[i] = k
                break
        else:
            owner[i] = len(merged)
            merged.append(box.astype(float).copy())
            best.append(probs[i])
    out = np.array(merged).reshape(-1, 4), np.array(best)
    return (*out, owner) if owners else out


def window_proposals(ev, model, device="cpu", raw=None):
    """All merged proposals for every 0.5 s window of one recording, best first. model must be on device.
    raw: a list that gets, per window, the merge input (frame ends, frame of each peak, probs, boxes, owner ranks)."""
    x, y, t, p = ev
    win_starts = np.arange(0, int(t[-1]) - finder.WIN_US + 1, finder.HOP_US)
    out = []
    for chunk in np.array_split(win_starts, max(1, -(-len(win_starts) // WINDOWS_PER_BATCH))):
        ends = (chunk[:, None] + finder.WIN_US * np.arange(1, N_FRAMES + 1) // N_FRAMES).ravel()
        i0, i1 = np.searchsorted(t, ends - FRAME_US), np.searchsorted(t, ends)
        frames = torch.from_numpy(np.stack([event_frame(x[a:b], y[a:b], p[a:b]) for a, b in zip(i0, i1)]))
        peaks = predict(model, frames, device)
        for w in range(len(chunk)):
            conf = np.concatenate([peaks[w * N_FRAMES + f][0] for f in range(N_FRAMES)])
            boxes = np.concatenate([peaks[w * N_FRAMES + f][1] for f in range(N_FRAMES)]) * SCALE
            with np.errstate(over="ignore"):                       # -inf padding becomes probability 0
                probs = 1 / (1 + np.exp(-conf))
            *proposals, owner = merge(probs, boxes, owners=True)
            out.append(tuple(proposals))
            if raw is not None:
                frame = np.repeat(np.arange(N_FRAMES), [len(peaks[w * N_FRAMES + f][0]) for f in range(N_FRAMES)])
                raw.append((ends[w * N_FRAMES:(w + 1) * N_FRAMES], frame, probs, boxes, owner))
    return out


def run_sequence(name, ev, tracks, model, max_cands=MAX_CANDS, proposals=None):
    """Same output as phase1_find.run_sequence; column 5 holds the detector probability."""
    proposals = window_proposals(ev, model) if proposals is None else proposals
    return finder2.run_sequence(name, {"max_cands": max_cands}, ev, tracks,
                                propose_fn=lambda _grids, w, prm: tuple(a[:prm["max_cands"]] for a in proposals[w]))


def load_events(name):
    ev = np.load(finder.seq_dir(name) / "Event/events.npy", mmap_mode="r")
    return (np.asarray(ev["x"]).astype(np.int32), np.asarray(ev["y"]).astype(np.int32),
            np.asarray(ev["t"]).astype(np.int64), np.asarray(ev["p"]).astype(np.float32))


def _check_merge():
    probs = np.array([0.9, 0.5, 0.05, 0.8])
    boxes = np.array([[100, 100, 120, 120], [125, 105, 145, 125], [0, 0, 5, 5], [400, 400, 410, 410]], float)
    m, b = merge(probs, boxes)
    assert np.allclose(m, [[100, 100, 145, 125], [400, 400, 410, 410]]) and np.allclose(b, [0.9, 0.8]), (m, b)
    assert list(merge(probs, boxes, owners=True)[2]) == [0, 0, -1, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    _check_merge()
    torch.set_num_threads(8)
    models = {seed: load_detector(args.detector, seed) for seed in SEEDS}
    rows = {(seed, c): {"found": 0, "drone_windows": 0, "false": 0, "minutes": 0.0} for seed in SEEDS for c in (1, 3, 5)}
    for name in load_splits("phase3")[1]:
        ev, tracks = load_events(name), finder.load_tracks(name)
        for seed, model in models.items():
            proposals = window_proposals(ev, model)
            for c in (1, 3, 5):
                res = run_sequence(name, ev, tracks, model, c, proposals)
                row = rows[(seed, c)]
                row["found"] += sum(g[-1] > 0 for g in res["gt"])
                row["drone_windows"] += len(res["gt"])
                row["false"] += int((res["cands"][:, 8] < 0).sum())
                row["minutes"] += res["minutes"]
        print(f"{name} done", flush=True)
    report = {"detector": str(args.detector), "n_frames": N_FRAMES, "min_prob": MIN_PROB, "merge_px": MERGE_PX, "by_boxes": {}}
    for c in (1, 3, 5):
        recall = [rows[(s, c)]["found"] / rows[(s, c)]["drone_windows"] for s in SEEDS]
        false = [rows[(s, c)]["false"] / rows[(s, c)]["minutes"] for s in SEEDS]
        report["by_boxes"][c] = {"recall": recall, "false_per_min": false}
        print(f"{c} boxes: recall {np.mean(recall):.3f} ± {np.std(recall, ddof=1):.3f}, "
              f"false boxes per minute {np.mean(false):.1f} ± {np.std(false, ddof=1):.1f}")
    args.out.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
