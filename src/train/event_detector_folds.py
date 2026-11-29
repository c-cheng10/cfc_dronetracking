"""Train the full-frame detector in 2 folds of the Phase 3 training recordings.

python -m src.train.event_detector_folds --out runs/fred-detector-phase3-folds

Each fold's detector never sees the recordings it later draws boxes on, so its boxes
on training recordings look like its boxes on validation (out-of-fold). The GRU
threshold, score fusion and GRU retraining in src/finder_fusion.py need that.

Fixed 2026-11-29 before any result (docs/PLAN_overnight_2026-11-29.md):
- Training recordings sorted by the drone class of their first track, then by name,
  and assigned alternately to fold 0 and fold 1.
- fold_k/ is trained on the other fold and predicts fold k.
- Training is src/train/event_detector.py unchanged: 8 epochs, seeds 0-4.
Validation AP is reported per fold as a check; validation stays held out from both.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.fred_detection import load_detection_split
from src.models.event_detector import STRIDE, EventDetector
from src.train.cnn import SEEDS
from src.train.event_detector import average_precision, encode_boxes, predict, train

EPOCHS = 8


def folds():
    """[fold 0 recordings, fold 1 recordings] of the Phase 3 training split."""
    order = sorted(load_splits("phase3")[0], key=lambda s: (next(iter(finder.load_tracks(s).values()))["cls"], s))
    return [order[0::2], order[1::2]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    cache = Path("runs/fred-detection-cache")
    val_images, val_labels = load_detection_split(load_splits("phase3")[1], cache)
    val_frames = torch.from_numpy(val_images)
    parts = folds()
    for k, predicts in enumerate(parts):
        out = args.out / f"fold_{k}"
        out.mkdir(parents=True, exist_ok=False)
        trained_on = parts[1 - k]
        images, labels = load_detection_split(trained_on, cache)
        h, w = images.shape[-2:]
        centres, boxes, _ = encode_boxes(labels, h // STRIDE, w // STRIDE, device)
        frames = torch.from_numpy(images)
        print(f"fold {k}: {len(frames):,} training frames from {len(trained_on)} recordings", flush=True)
        runs = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = EventDetector().to(device)
            train(frames, centres, boxes, model, EPOCHS, seed)
            preds = predict(model, val_frames, device)
            runs.append({"seed": seed, "ap50": average_precision(preds, val_labels, 0.5),
                         "ap75": average_precision(preds, val_labels, 0.75)})
            torch.save({n: v.cpu() for n, v in model.state_dict().items()}, out / f"seed_{seed}.pt")
            print(f"fold {k} seed {seed}: validation AP50 {runs[-1]['ap50']:.4f}", flush=True)
        (out / "results.json").write_text(json.dumps({
            "split": "phase3", "fold": k, "device": device, "epochs": EPOCHS, "trained_on": trained_on,
            "predicts": predicts, "runs": runs,
            "validation_ap50": {"mean": float(np.mean([r["ap50"] for r in runs])),
                                "std": float(np.std([r["ap50"] for r in runs], ddof=1))}}, indent=2) + "\n")
        del frames, centres, boxes, images


if __name__ == "__main__":
    main()
