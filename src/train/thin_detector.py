"""Fine-tune the CNN detector on converted FRED frames with events thinned, so it boxes drones as sparse as ours.
Why: docs/LIVE_DEMO_RESULTS_2026-11-30.md ("What the GRU sees"): our 10 m drone gives 15% of the events a converted
FRED drone of the same size gives, and the CNN boxed something in only 12-31% of windows at that range.

python -m src.train.thin_detector --check                                        # synthetic, no data needed
python -m src.train.thin_detector --converted data/FRED_silky/t1 --out runs/silky-t1/thin-detector

Frames are src/data/silky_training.py's: per-polarity event counts over 33.3 ms at native 426x240 (padded to 428),
as the live demo builds them from our camera, for the Phase 3 training recordings. Keeping each event with probability
k turns a pixel's count c into a Binomial(c, k) draw, so thinning is applied to the frames directly: every epoch each
frame is shown as recorded with probability 1 / VERSIONS, otherwise thinned at k drawn from U(KEEP_MIN, 1), the same
mix as src/train/thin_gru.py. --versions 1 trains the control arm: the same fine-tune, never thinned.

Fixed before any result: start from runs/fred-detector-phase3 seed N (trained 8 epochs at 0.001 on halved FRED
frames), 4 epochs at 0.0001, batch 16, the loss and box encoding of src/train/event_detector.py, seeds 0-4, last epoch
kept. Validation AP50 and AP75 on the Phase 3 validation frames as recorded and thinned to 15% (fixed draw), for this
model and the starting weights, paired by seed. Nothing is chosen on validation.

Output: seed_N.pt and results.json with "split": "phase3", so src/finder_cnn.load_detector, `src.live_demo --detector`
and `src.eval_silky --detector` load it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data import fred_detection
from src.data.cnn_windows import load_splits
from src.data.silky_training import converted
from src.models.event_detector import STRIDE, EventDetector
from src.train.cnn import SEEDS
from src.train.event_detector import BATCH_SIZE, average_precision, describe_split, encode_boxes, predict, training_loss

START = Path("runs/fred-detector-phase3")
EPOCHS, LEARNING_RATE = 4, 0.0001
VERSIONS, KEEP_MIN = 4, 0.1
VAL_KEEP = 0.15


def thin(frames, keep, generator):
    """uint8 counts [B, 2, H, W] -> Binomial(count, keep) per pixel; keep is a scalar or one value per frame."""
    keep = torch.as_tensor(keep, dtype=torch.float32).reshape(-1, 1, 1, 1).expand(frames.shape)
    return torch.binomial(frames.float(), keep, generator=generator).to(torch.uint8)


def train(model, frames, centres, boxes, epochs, lr, seed, device, versions=VERSIONS):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(1000 + seed)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(frames))
        total = 0.0
        for indices in order.split(BATCH_SIZE):
            batch = frames[indices]
            draw = torch.rand(len(indices), generator=generator)
            keep = torch.where(draw < 1 / versions, torch.ones(len(indices)),
                               KEEP_MIN + (1 - KEEP_MIN) * torch.rand(len(indices), generator=generator))
            batch = thin(batch, keep, generator).to(device=device, dtype=torch.float32).log1p_()
            optimizer.zero_grad(set_to_none=True)
            scores, geometry = model(batch)
            d = indices.to(device)
            loss = training_loss(scores, geometry, centres[d], boxes[d])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        mean = total / len(frames)
        if not np.isfinite(mean):
            raise FloatingPointError(f"seed {seed}, epoch {epoch}: non-finite loss")
        print(f"seed {seed} epoch {epoch}/{epochs}: loss {mean:.4f}", flush=True)


def score(model, frames, labels, device):
    predictions = predict(model, frames, device)
    return {"ap50": average_precision(predictions, labels, 0.50), "ap75": average_precision(predictions, labels, 0.75)}


def run(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    cache = Path("runs/silky-cache") / Path(args.converted).resolve().name / "detection"
    with converted(args.converted):
        train_seq, val_seq = load_splits("phase3")
        if args.sequences:
            train_seq, val_seq = train_seq[:args.sequences], val_seq[:args.sequences]
        train_images, train_labels = fred_detection.load_detection_split(train_seq, cache)
        val_images, val_labels = fred_detection.load_detection_split(val_seq, cache)
    height, width = train_images.shape[-2:]
    if height % STRIDE or width % STRIDE:
        raise ValueError("frame size must divide the model stride")
    centres, boxes, collisions = encode_boxes(train_labels, height // STRIDE, width // STRIDE, device)
    train_frames, val_frames = torch.from_numpy(train_images), torch.from_numpy(val_images)
    val_thinned = torch.cat([thin(b, VAL_KEEP, torch.Generator().manual_seed(7)) for b in val_frames.split(256)])
    print(f"{device}: {len(train_frames):,} training frames, {len(val_frames):,} validation, {width}x{height}", flush=True)
    runs = []
    for seed in args.seeds:
        torch.manual_seed(seed)
        start = EventDetector()
        start.load_state_dict(torch.load(args.start / f"seed_{seed}.pt", map_location="cpu"))
        start.to(device)
        result = {"seed": seed}
        for cond, frames in (("recorded", val_frames), ("thinned", val_thinned)):
            result[f"start {cond}"] = score(start, frames, val_labels, device)
        model = EventDetector()
        model.load_state_dict({k: v.cpu() for k, v in start.state_dict().items()})
        model.to(device)
        train(model, train_frames, centres, boxes, args.epochs, args.lr, seed, device, args.versions)
        for cond, frames in (("recorded", val_frames), ("thinned", val_thinned)):
            result[f"thin {cond}"] = score(model, frames, val_labels, device)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, args.out / f"seed_{seed}.pt")
        runs.append(result)
        print(f"seed {seed}: AP50 recorded {result['start recorded']['ap50']:.3f} -> {result['thin recorded']['ap50']:.3f}, "
              f"thinned to {VAL_KEEP:.0%} {result['start thinned']['ap50']:.3f} -> {result['thin thinned']['ap50']:.3f}",
              flush=True)
    summary = {}
    for cond in ("recorded", "thinned"):
        for metric in ("ap50", "ap75"):
            a = np.array([r[f"thin {cond}"][metric] for r in runs])
            b = np.array([r[f"start {cond}"][metric] for r in runs])
            summary[f"{cond} {metric}"] = {"thin_mean": float(a.mean()), "start_mean": float(b.mean()),
                                           "paired_diff_mean": float((a - b).mean()),
                                           "paired_diff_std": float((a - b).std(ddof=1)) if len(a) > 1 else None,
                                           "thin_higher": int((a > b).sum())}
    report = {"split": "phase3", "device": device, "converted": str(args.converted), "start": str(args.start),
              "epochs": args.epochs, "learning_rate": args.lr, "batch_size": BATCH_SIZE, "versions": args.versions,
              "keep_min": KEEP_MIN, "validation_keep": VAL_KEEP, "frame_height": height, "frame_width": width,
              "training_grid_collisions": collisions, "training": describe_split(train_seq, train_labels),
              "validation": describe_split(val_seq, val_labels), "runs": runs, "validation_summary": summary}
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


def _check():
    """Binomial thinning keeps counts within bounds and the mean near keep x count; keep 1 is the identity."""
    g = torch.Generator().manual_seed(0)
    frames = torch.randint(0, 50, (64, 2, 24, 32), dtype=torch.uint8)
    assert torch.equal(thin(frames, 1.0, g), frames)
    out = thin(frames, 0.15, g)
    assert (out <= frames).all()
    ratio = out.float().sum() / frames.float().sum()
    assert abs(ratio - 0.15) < 0.01, ratio
    per = thin(frames[:2], torch.tensor([1.0, 0.0]), g)
    assert torch.equal(per[0], frames[0]) and per[1].sum() == 0
    print(f"ok: thinning to 15% keeps {ratio:.3f} of the counts, never more than recorded; per-frame keep works")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", type=Path, default=START)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--versions", type=int, default=VERSIONS,
                    help="1 = never thinned: the control arm, which separates thinning from adapting to the frames")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    ap.add_argument("--sequences", type=int, help="smoke test: only the first N training and validation recordings")
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.converted is None or args.out is None:
        ap.error("--converted and --out are required")
    run(args)


if __name__ == "__main__":
    main()
