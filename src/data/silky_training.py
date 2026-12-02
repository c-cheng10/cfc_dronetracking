"""Training data from FRED converted to our camera (src/data/silky_convert.py), for the CNN detector and the GRU.
Handoff: docs/HANDOFF_silkyev_dataset_2026-12-01.md, step 3.

python -m src.data.silky_training --check                                   # self-test on a synthetic recording
python -m src.data.silky_training build --converted data/FRED_silky/t1      # windows CSVs + caches, Phase 3 train and val
python -m src.data.silky_training detector --converted data/FRED_silky/t1 -- --split phase3 --out runs/silky-t1/detector
python -m src.data.silky_training packets --converted data/FRED_silky/t1 -- --split phase3 --arm time_gru --out runs/silky-t1/gru
(packets: one process only; --parallel would start workers that read FRED, so it is refused)

The shared loaders (src/phase1_fft.py, src/data/fred_detection.py, cnn_windows, event_packets, window_cache) read
FRED at 1280x720 from data/FRED and cache under runs/. `converted(root)` repoints them, for the duration of a `with`
block, at a converted root at 426x240, so the trainers run unchanged:
- recordings come from <root>/<split>/<num>/<num>/ (coordinates.txt there already has the box corners divided by 3);
- the sensor is 426x240; Phase 1's pixel settings shrink by the factor (background margin 10 -> 3.3 px, active-box
  search step 8 -> 3 px). The shifted-background offsets (up to 450 px) are not rescaled, so most shifted boxes fall
  off the smaller frame; neither trainer uses shifted windows (cnn_windows keeps drone and active ones);
- the window CSVs go to experiments/csv_silky/<root name>/, and every cache to runs/silky-cache/<root name>/, so
  nothing collides with the FRED CSVs and caches;
- CNN frames are counts per polarity at native 426x240 (no halving: one converted pixel is already one of ours), as the
  live demo builds them from our camera, padded with 2 empty columns to 428 so the width divides the model stride 4.
"""

import argparse
import contextlib
import sys
from pathlib import Path

import numpy as np

from src import phase1_fft as phase1
from src.data import cnn_windows, event_packets, fred_detection, silky_convert as silky, window_cache
from src.models.event_detector import STRIDE

FRAME_W = -(-silky.OUT_W // STRIDE) * STRIDE             # 428: 426 padded to the stride


def _patches(root):
    root = Path(root).resolve()
    tag = root.name
    f = silky.FACTOR
    return [
        (phase1, "seq_dir", lambda seq: silky.sequence_root(root, seq)),
        (phase1, "SENSOR_W", silky.OUT_W), (phase1, "SENSOR_H", silky.OUT_H),
        (phase1, "MARGIN_PX", phase1.MARGIN_PX / f),
        (phase1, "ACTIVE_STRIDE_PX", round(phase1.ACTIVE_STRIDE_PX / f)),
        (phase1, "CSV_DIR", phase1.OUT_DIR / "csv_silky" / tag),
        (window_cache, "CACHE", phase1.REPO / "runs" / "silky-cache" / tag),
        (event_packets, "CACHE", phase1.REPO / "runs" / "silky-cache" / tag),
        (fred_detection, "SCALE", 1), (fred_detection, "HEIGHT", silky.OUT_H), (fred_detection, "WIDTH", FRAME_W),
    ]


@contextlib.contextmanager
def converted(root):
    """Within the block, the shared loaders read the converted recordings under root (see the module docstring)."""
    if not Path(root).is_dir():
        raise FileNotFoundError(root)
    saved = []
    try:
        for module, name, value in _patches(root):
            saved.append((module, name, getattr(module, name)))
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in reversed(saved):
            setattr(module, name, value)


def build(root, splits=("phase3",)):
    """Window CSVs and caches for the training and validation recordings; prints what each split holds."""
    with converted(root):
        for split in splits:
            for part, names in zip(("train", "validation"), cnn_windows.load_splits(split), strict=True):
                for name in names:
                    if not phase1.csv_path(name).is_file():
                        phase1.run_sequence(name)
                packets, _, labels, rows = event_packets.load_packets(names)
                images, boxes = fred_detection.load_detection_split(names, phase1.REPO / "runs" / "silky-cache"
                                                                    / Path(root).name / "detection")
                print(f"{split} {part}: {len(names)} recordings; GRU windows {len(rows):,} ({labels.sum():,} drone); "
                      f"CNN frames {len(images):,} of {images.shape[-1]}x{images.shape[-2]} with "
                      f"{sum(map(len, boxes)):,} boxes", flush=True)


def _run_trainer(module_main, root, argv):
    with converted(root):
        sys.argv = [sys.argv[0], *argv]
        module_main()


def _check():
    """On a synthetic converted recording: the loaders inside `converted` read it at 426x240, the CNN frames are
    428 wide with the boxes unchanged, the GRU windows count the box's events, and everything is restored after."""
    import tempfile
    from src.data.ecf_convert import OUT_DTYPE
    rng = np.random.default_rng(0)
    n, dur = 400_000, 12_000_000
    t = np.sort(rng.integers(0, dur, n))
    x = np.where(rng.random(n) < 0.6, 200 + rng.integers(0, 14, n), rng.integers(0, silky.OUT_W, n))
    y = np.where(x >= 200, 100 + rng.integers(0, 10, n), rng.integers(0, silky.OUT_H, n))
    with tempfile.TemporaryDirectory() as tmp:
        seq = silky.sequence_root(tmp, "train/1")
        (seq / "Event").mkdir(parents=True)
        ev = np.empty(n, OUT_DTYPE)
        ev["x"], ev["y"], ev["p"], ev["t"] = x, y, rng.integers(0, 2, n), t
        np.save(seq / "Event/events.npy", ev)
        with open(seq / "coordinates.txt", "w") as fh:
            for k in range(0, dur, 33_333):
                fh.write(f"{k / 1e6:.6f}: 200.0, 100.0, 214.0, 110.0, 1, DJI Mini 2\n")
        before = {(m.__name__, a): getattr(m, a) for m, a, _ in _patches(tmp)}
        with converted(tmp):
            phase1.CSV_DIR = Path(tmp) / "csv"
            window_cache.CACHE = event_packets.CACHE = Path(tmp) / "cache"
            phase1.run_sequence("train/1")
            packets, _, labels, rows = event_packets.load_packets(["train/1"])
            images, boxes = fred_detection.load_detection_split(["train/1"], Path(tmp) / "det")
        after = {(m.__name__, a): getattr(m, a) for m, a, _ in _patches(tmp)}
        assert images.shape[1:] == (2, silky.OUT_H, FRAME_W), images.shape
        assert np.allclose(boxes[0], [[200, 100, 214, 110]]), boxes[0]
        assert labels.any() and all(float(r["box_x2"]) <= silky.OUT_W for r in rows)
        drone = [r for r in rows if r["label"] == "1"]
        assert all(int(r["event_count"]) > 0 for r in drone)
        assert before == after, "patches not restored"
        print(f"ok: {len(rows)} GRU windows ({len(drone)} drone), {len(images)} CNN frames of "
              f"{images.shape[-1]}x{images.shape[-2]}, boxes unchanged, loaders restored")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=("build", "detector", "packets"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path, help="output root of silky_convert, e.g. data/FRED_silky/t1")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    args, rest = ap.parse_args(argv[:cut]), argv[cut + 1:]      # after --: the trainer's own arguments
    if args.check:
        return _check()
    if args.command is None or args.converted is None:
        ap.error("a command and --converted are required")
    if args.command == "build":
        return build(args.converted)
    if args.command == "detector":
        from src.train.event_detector import main as trainer
    else:
        from src.train.packets import main as trainer
        if any(a.startswith("--parallel") for a in rest):    # worker processes start fresh, without the redirection
            ap.error("--parallel is not supported here: the seeds' processes would read FRED, not the converted root")
    _run_trainer(trainer, args.converted, rest)


if __name__ == "__main__":
    main()
