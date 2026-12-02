"""Fine-tune time_gru on converted FRED with events thinned, so it learns drones as sparse as ours at range.
Why: docs/LIVE_DEMO_RESULTS_2026-11-30.md ("What the GRU sees"). Our 10 m drone gives 15% of the events a converted
FRED drone of the same size gives; thinned to that, FRED drones fire the GRU in 45% of windows instead of 92%.

python -m src.train.thin_gru --check                                             # synthetic, no data needed
python -m src.train.thin_gru --converted data/FRED_silky/t1 --out runs/silky-t1/thin-gru

Training windows are the Phase 3 training recordings' drone and active-background windows, built from the converted
recordings by src/data/silky_training.py. Each window is packetised VERSIONS times: once as recorded and VERSIONS - 1
times with each event kept at a rate drawn per window from U(KEEP_MIN, 1), then re-packetised, as a farther drone or a
less sensitive sensor would give (src/train/event_shift.py's thinning, used there only for scoring). Every epoch each
window is shown as one of its versions, picked uniformly. --versions 1 trains the control arm: the same
fine-tune on the same converted windows, never thinned. Background windows are thinned too, so the count alone can't
separate the classes.

Fixed before any result: start from runs/phase3-2026-11-24/lr0.01/time_gru seed N, 10 epochs at 0.001 (the E6
fine-tune that matched a 40-epoch retrain, docs/RESULTS_overnight_2026-11-29.md), batch 128, gradient norm clipped
at 1, last epoch kept, seeds 0-4, the original training count statistics (so src/live_demo.py's count scaling stays
right), threshold from the training negatives as recorded (src/train/packets.py's rule). Nothing is chosen on
validation. Validation is scored as recorded and thinned to 15% (our far drone's yield), for this model and for the
starting weights, paired by seed.

Output, like src/train/packets.py: seed_N.pt, seed_N.json, results.json (runs carry threshold, count_mean, count_std),
so `python -m src.live_demo --gru <out>` and `python -m src.eval_silky --gru <out>` load it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import phase1_fft as phase1
from src.data import event_packets
from src.data.cnn_windows import load_splits
from src.data.silky_training import converted
from src.models.packet_models import PACKET_ARMS
from src.phase1_multiseq import metrics, tune_threshold
from src.train.cnn import BATCH_SIZE, SEEDS
from src.train.packets import batch, predict, tensors
from src.train.recurrent import CLIP

START = Path("runs/phase3-2026-11-24/lr0.01/time_gru")
EPOCHS, LEARNING_RATE = 10, 0.001
VERSIONS, KEEP_MIN = 4, 0.1
VAL_KEEP = 0.15
COUNT_STATS = (7.447931289672852, 2.3163297176361084)   # runs/live_demo_count_stats.json: time_gru's training stats
CACHE_VERSION = 1


def thinned_versions(sequence, versions, keep_min, seed, fixed_keep=None):
    """{version: packets per window}, {version: event count per window}, rows. Version 0 is as recorded."""
    split, num = sequence.split("/")
    rng = np.random.default_rng([seed, int(num), {"train": 0, "test": 1}.get(split, 2)])
    counts = {v: [] for v in range(versions)}

    def make(v):
        def fn(t, p, x, y):
            if v:
                keep = fixed_keep if fixed_keep is not None else rng.uniform(keep_min, 1.0)
                k = rng.random(len(t)) < keep
                t, p, x, y = t[k], p[k], x[k], y[k]
            counts[v].append(len(t))
            return t, p, x, y
        return fn

    packets, rows = event_packets.build_sequence(sequence, {v: make(v) for v in range(versions)})
    return packets, {v: np.array(c) for v, c in counts.items()}, rows


def load_versions(sequences, versions, keep_min, fixed_keep=None):
    """Cached thinned_versions for several recordings -> (list per version of packets, counts per version, labels)."""
    cache = event_packets.CACHE
    cache.mkdir(parents=True, exist_ok=True)
    tag = f"k{fixed_keep}" if fixed_keep is not None else f"u{keep_min}"
    all_packets, all_counts, labels = [[] for _ in range(versions)], [[] for _ in range(versions)], []
    for s in sequences:
        path = cache / f"thin_{s.replace('/', '_')}_v{versions}_{tag}.npz"
        stat = phase1.csv_path(s).stat()
        key = np.array([CACHE_VERSION, event_packets.CACHE_VERSION, stat.st_size, stat.st_mtime_ns])
        if path.is_file() and np.array_equal(np.load(path)["key"], key):
            with np.load(path) as d:
                for v in range(versions):
                    all_packets[v] += np.split(d[f"p{v}"], d[f"o{v}"][1:-1])
                    all_counts[v] += list(d[f"n{v}"])
                labels += list(d["labels"])
            continue
        packets, counts, rows = thinned_versions(s, versions, keep_min, 0, fixed_keep)
        arrays = {"key": key, "labels": np.array([int(r["label"]) for r in rows], bool)}
        for v in range(versions):
            arrays[f"p{v}"] = np.concatenate(packets[v])
            arrays[f"o{v}"] = np.concatenate(([0], np.cumsum([len(p) for p in packets[v]])))
            arrays[f"n{v}"] = counts[v]
            all_packets[v] += packets[v]
            all_counts[v] += list(counts[v])
        labels += list(arrays["labels"])
        partial = path.with_name(path.stem + ".tmp.npz")
        np.savez(partial, **arrays)
        partial.replace(path)
        print(f"{s}: {len(rows)} windows x {versions} versions", flush=True)
    return all_packets, [np.array(c, np.float32) for c in all_counts], np.array(labels, bool)


def stores(packets, counts):
    """Versions stacked: (gap [V, N, MAX_PACKETS], data [V, N, MAX_PACKETS, F], length [V, N], count [V, N])."""
    feature_set, constant_gap, _ = PACKET_ARMS["time_gru"]
    per = [tensors(p, np.log1p(n).astype(np.float32), feature_set, constant_gap, COUNT_STATS)
           for p, n in zip(packets, counts, strict=True)]
    return tuple(torch.stack([v[k] for v in per]) for k in range(4))


def version(stacked, v):
    """One version as src/train/packets.py's store tuple."""
    return tuple(a[v] for a in stacked)


def mixed_batch(stacked, index, choice):
    """One batch with sample i taken from version choice[i], shaped like src/train/packets.py's batch()."""
    gap, data, length, count = stacked
    pick = torch.as_tensor(choice)
    n = length[pick, index]
    longest = int(n.max())
    mask = torch.arange(longest)[None] < n[:, None]
    return gap[pick, index, :longest], data[pick, index, :longest], mask, count[pick, index]


def train_seed(seed, train, val, args):
    _, _, build = PACKET_ARMS["time_gru"]
    targets = torch.from_numpy(train["labels"].astype(np.float32))
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(targets) - targets.sum()) / targets.sum())
    torch.manual_seed(seed)
    pick = np.random.default_rng(1000 + seed)
    start = build(2)
    start.load_state_dict(torch.load(args.start / f"seed_{seed}.pt", map_location="cpu"))
    model = build(2)
    model.load_state_dict(start.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    losses, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(targets)).split(BATCH_SIZE):
            choice = pick.integers(0, train["stores"][0].shape[0], len(index))
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(*mixed_batch(train["stores"], index, choice)), targets[index])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
            total += loss.item() * len(index)
        losses.append(total / len(targets))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"seed {seed}: non-finite loss")
        print(f"seed {seed} epoch {epoch}/{args.epochs}: loss {losses[-1]:.4f} ({(time.time() - t0) / epoch:.0f} s/epoch)",
              flush=True)
    run = {"seed": seed, "losses": losses, "count_mean": COUNT_STATS[0], "count_std": COUNT_STATS[1]}
    for name, m in (("thin", model), ("start", start)):
        threshold = tune_threshold(predict(m, version(train["stores"], 0))[~train["labels"]])
        if name == "thin":
            run["threshold"] = threshold
        for cond, store, y in (("recorded", val["recorded"], val["labels"]), ("thinned", val["thinned"], val["labels"])):
            s = predict(m, store)
            run[f"{name} {cond}"] = metrics(s[y], s[~y], threshold)
    print(f"seed {seed}: AUC recorded {run['start recorded']['auc']:.3f} -> {run['thin recorded']['auc']:.3f}, "
          f"thinned to {VAL_KEEP:.0%} {run['start thinned']['auc']:.3f} -> {run['thin thinned']['auc']:.3f}; recall thinned "
          f"{run['start thinned']['recall']:.3f} -> {run['thin thinned']['recall']:.3f}", flush=True)
    return run, model.state_dict()


def summary(runs):
    out = {}
    for cond in ("recorded", "thinned"):
        for metric in ("auc", "recall", "fa_per_min"):
            a = np.array([r[f"thin {cond}"][metric] for r in runs])
            b = np.array([r[f"start {cond}"][metric] for r in runs])
            out[f"{cond} {metric}"] = {"thin_mean": float(a.mean()), "start_mean": float(b.mean()),
                                       "paired_diff_mean": float((a - b).mean()),
                                       "paired_diff_std": float((a - b).std(ddof=1)) if len(a) > 1 else None,
                                       "thin_higher": int((a > b).sum())}
    return out


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    with converted(args.converted):
        train_seq, val_seq = load_splits("phase3")
        if args.sequences:
            train_seq, val_seq = train_seq[:args.sequences], val_seq[:args.sequences]
        tp, tn, ty = load_versions(train_seq, args.versions, args.keep_min)
        vp, vn, vy = load_versions(val_seq, 2, 0.0, fixed_keep=VAL_KEEP)
    train = {"stores": stores(tp, tn), "labels": ty}
    vs = stores(vp, vn)
    val = {"recorded": version(vs, 0), "thinned": version(vs, 1), "labels": vy}
    print(f"{len(ty):,} training windows ({ty.sum():,} drone) x {args.versions} versions; {len(vy):,} validation", flush=True)
    runs = []
    for seed in args.seeds:
        r, state = train_seed(seed, train, val, args)
        runs.append(r)
        torch.save(state, args.out / f"seed_{seed}.pt")
        (args.out / f"seed_{seed}.json").write_text(json.dumps({
            "arm": "time_gru", "feature_set": "time", "learning_rate": args.lr, "seed": seed, "count_mean": COUNT_STATS[0],
            "count_std": COUNT_STATS[1], "threshold": r["threshold"]}, indent=2) + "\n")
    report = {"arm": "time_gru", "split": "phase3", "converted": str(args.converted), "start": str(args.start),
              "epochs": args.epochs, "learning_rate": args.lr, "batch_size": BATCH_SIZE, "clip": CLIP,
              "versions": args.versions, "keep_min": args.keep_min, "validation_keep": VAL_KEEP,
              "training": train_seq, "validation": val_seq, "runs": runs, "validation_summary": summary(runs)}
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["validation_summary"], indent=1))


def _check():
    """Thinning keeps version 0 as recorded and cuts the others' counts by about the mean keep rate; a mixed batch
    takes each sample from the version asked for."""
    rng = np.random.default_rng(0)
    pk = [[rng.random((n, 6)).astype(np.float32) for n in (5, 9, 3)] for _ in range(3)]
    stacked = stores(pk, [np.array([50., 90., 30.], np.float32)] * 3)
    out = mixed_batch(stacked, torch.tensor([0, 1, 2]), [2, 0, 1])
    for i, v in enumerate((2, 0, 1)):
        n = len(pk[v][i])
        assert torch.allclose(out[1][i, :n], stacked[1][v, i, :n]) and out[2][i].sum() == n
    t = np.sort(rng.uniform(0, 500, 20_000))
    calls = []
    def fake_build(sequence, shifts):
        res = {k: [fn(t, np.ones_like(t), t * 0, t * 0)[0] for _ in range(50)] for k, fn in shifts.items()}
        calls.append(res)
        return {k: [np.zeros((1, 6))] * 50 for k in shifts}, [{"label": "1"}] * 50
    real, event_packets.build_sequence = event_packets.build_sequence, fake_build
    try:
        _, counts, _ = thinned_versions("train/1", 4, 0.1, 0)
    finally:
        event_packets.build_sequence = real
    assert (counts[0] == len(t)).all()
    mean_keep = np.mean([counts[v] / len(t) for v in (1, 2, 3)])
    assert abs(mean_keep - 0.55) < 0.06, mean_keep
    print(f"ok: mixed batches pick the right version; version 0 keeps every event, versions 1-3 keep {mean_keep:.2f} "
          f"on average (expected 0.55 for U(0.1, 1))")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", type=Path, default=START)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--versions", type=int, default=VERSIONS)
    ap.add_argument("--keep-min", type=float, default=KEEP_MIN)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sequences", type=int, help="smoke test: only the first N training and validation recordings")
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.converted is None or args.out is None:
        ap.error("--converted and --out are required")
    run(args)


if __name__ == "__main__":
    main()
