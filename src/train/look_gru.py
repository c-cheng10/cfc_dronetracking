"""Fine-tune time_gru on converted FRED made to look like our camera's far drone: fewer events, bursty timing and runs
of one polarity. Otherwise exactly src/train/thin_gru.py, so runs/silky-t1/thin-gru (random thinning only) is the
control. The real test is our own footage (src/eval_ours.py), which this never trains on.

python -m src.train.look_gru --check
python -m src.train.look_gru --converted data/FRED_silky/t1 --out runs/silky-t1/look-gru

Why (docs/LIVE_DEMO_RESULTS_2026-11-30.md, "Bursty thinning" and polarity runs): matched one difference at a time on
FRED training windows with 10-20 px drones, the live GRU's score falls from +4.6 to about -0.5 with our yield (15% of
the events), and to about -2.1 to -2.8 with our bursty timing and runs of one polarity added. A GRU that has seen those
should score such windows higher.

Versions, fixed before any result: each training window is packetised VERSIONS times. Version 0 is as recorded. Each
other version keeps events at a rate drawn from U(KEEP_MIN, 1) as thin_gru does; then, independently with probability
0.5 each:
- bursts: time alternates between on and off stretches with exponential lengths of mean ON (from U(40, 320) ms) and
  OFF (from U(10, 90) ms); events in on stretches are kept with probability min(1, (on + off) / on), so the window's
  rate is about the same as without bursts where that's possible;
- polarity runs: the kept events' polarities, in time order, become alternating ON and OFF runs of mean length L from
  U{3, ..., 12} events, keeping the window's ON share (src/polarity_runs.py).
The ranges centre on what matched our far clip (bursts 160 / 90 ms, runs of 8).
Validation (measurement only): Phase 3 validation as recorded and with "our look" (15% at random, bursts 160 / 90 ms,
runs of 8, fixed seed), for this model, the starting weights and thin-gru, paired by seed.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import phase1_fft as phase1
from src.data import event_packets
from src.data.cnn_windows import load_splits
from src.data.silky_training import converted
from src.models.packet_models import PACKET_ARMS
from src.phase1_multiseq import metrics
from src.polarity_runs import polarity_runs
from src.train.cnn import SEEDS
from src.train.packets import predict
from src.train.thin_gru import (EPOCHS, KEEP_MIN, LEARNING_RATE, START, VERSIONS, stores, summary, train_seed,
                                version)

CACHE_VERSION = 1
LOOK_VAL = {"keep": 0.15, "on_ms": 160.0, "off_ms": 90.0, "run_len": 8}


def burst_keep(t_ms, on_ms, off_ms, rng):
    """Keep mask over event times in ms from the window start: on/off stretches, exponential lengths."""
    edges, state, states = [-rng.uniform(0, on_ms + off_ms)], rng.random() < on_ms / (on_ms + off_ms), []
    end = phase1.WIN * phase1.BIN_US / 1000
    while edges[-1] < end:
        states.append(state)
        edges.append(edges[-1] + rng.exponential(on_ms if state else off_ms))
        state = not state
    k = np.clip(np.searchsorted(edges, t_ms, side="right") - 1, 0, len(states) - 1)
    q = min(1.0, (on_ms + off_ms) / on_ms)
    return np.asarray(states)[k] & (rng.random(len(t_ms)) < q)


def look(t, p, x, y, rng, keep, bursts, runs):
    """One window's events (t in ms) -> thinned, optionally bursty, optionally with polarity runs."""
    k = rng.random(len(t)) < keep
    t, p, x, y = t[k], p[k], x[k], y[k]
    if bursts is not None and len(t):
        k = burst_keep(t, *bursts, rng)
        t, p, x, y = t[k], p[k], x[k], y[k]
    if runs is not None and len(t):
        p = polarity_runs(len(t), float(p.mean()), runs, rng).astype(p.dtype)
    return t, p, x, y


def look_versions(sequence, versions, seed, fixed=None):
    split, num = sequence.split("/")
    rng = np.random.default_rng([seed, int(num), {"train": 0, "test": 1}.get(split, 2), 7])
    counts = {v: [] for v in range(versions)}

    def make(v):
        def fn(t, p, x, y):
            if v:
                if fixed:
                    t, p, x, y = look(t, p, x, y, rng, fixed["keep"], (fixed["on_ms"], fixed["off_ms"]), fixed["run_len"])
                else:
                    bursts = (rng.uniform(40, 320), rng.uniform(10, 90)) if rng.random() < 0.5 else None
                    runs = int(rng.integers(3, 13)) if rng.random() < 0.5 else None
                    t, p, x, y = look(t, p, x, y, rng, rng.uniform(KEEP_MIN, 1.0), bursts, runs)
            counts[v].append(len(t))
            return t, p, x, y
        return fn

    packets, rows = event_packets.build_sequence(sequence, {v: make(v) for v in range(versions)})
    return packets, {v: np.array(c) for v, c in counts.items()}, rows


def load_look(sequences, versions, fixed=None):
    cache = event_packets.CACHE
    cache.mkdir(parents=True, exist_ok=True)
    tag = "lookval" if fixed else "look"
    all_p, all_n, labels = [[] for _ in range(versions)], [[] for _ in range(versions)], []
    for s in sequences:
        path = cache / f"{tag}_{s.replace('/', '_')}_v{versions}.npz"
        stat = phase1.csv_path(s).stat()
        key = np.array([CACHE_VERSION, event_packets.CACHE_VERSION, stat.st_size, stat.st_mtime_ns])
        if path.is_file() and np.array_equal(np.load(path)["key"], key):
            with np.load(path) as d:
                for v in range(versions):
                    all_p[v] += np.split(d[f"p{v}"], d[f"o{v}"][1:-1])
                    all_n[v] += list(d[f"n{v}"])
                labels += list(d["labels"])
            continue
        packets, counts, rows = look_versions(s, versions, 0, fixed)
        arrays = {"key": key, "labels": np.array([int(r["label"]) for r in rows], bool)}
        for v in range(versions):
            arrays[f"p{v}"] = np.concatenate(packets[v])
            arrays[f"o{v}"] = np.concatenate(([0], np.cumsum([len(q) for q in packets[v]])))
            arrays[f"n{v}"] = counts[v]
            all_p[v] += packets[v]
            all_n[v] += list(counts[v])
        labels += list(arrays["labels"])
        partial = path.with_name(path.stem + ".tmp.npz")
        np.savez(partial, **arrays)
        partial.replace(path)
        print(f"{s}: {len(rows)} windows x {versions} versions ({tag})", flush=True)
    return all_p, [np.array(c, np.float32) for c in all_n], np.array(labels, bool)


def score_saved(run_dir, seed, val, theta=None):
    _, _, build = PACKET_ARMS["time_gru"]
    m = build(2)
    m.load_state_dict(torch.load(Path(run_dir) / f"seed_{seed}.pt", map_location="cpu"))
    if theta is None:
        theta = {r["seed"]: r for r in json.loads((Path(run_dir) / "results.json").read_text())["runs"]}[seed]["threshold"]
    out = {}
    for cond in ("recorded", "look"):
        s = predict(m, val[cond])
        out[cond] = metrics(s[val["labels"]], s[~val["labels"]], theta)
    return out


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    with converted(args.converted):
        train_seq, val_seq = load_splits("phase3")
        if args.sequences:
            train_seq, val_seq = train_seq[:args.sequences], val_seq[:args.sequences]
        tp, tn, ty = load_look(train_seq, args.versions)
        vp, vn, vy = load_look(val_seq, 2, fixed=LOOK_VAL)
    train = {"stores": stores(tp, tn), "labels": ty}
    vs = stores(vp, vn)
    # train_seed reports "thinned" for its second validation set: here that is "our look"
    val = {"recorded": version(vs, 0), "thinned": version(vs, 1), "labels": vy}
    val_named = {"recorded": version(vs, 0), "look": version(vs, 1), "labels": vy}
    print(f"{len(ty):,} training windows x {args.versions} versions; {len(vy):,} validation", flush=True)
    runs = []
    for seed in args.seeds:
        r, state = train_seed(seed, train, val, args)
        r = {k.replace("thinned", "look"): v for k, v in r.items()}
        if (args.control / f"seed_{seed}.pt").is_file():
            r.update({f"thin-gru {c}": v for c, v in score_saved(args.control, seed, val_named).items()})
        runs.append(r)
        torch.save(state, args.out / f"seed_{seed}.pt")
        (args.out / f"seed_{seed}.json").write_text(json.dumps({
            "arm": "time_gru", "feature_set": "time", "learning_rate": args.lr, "seed": seed,
            "count_mean": r["count_mean"], "count_std": r["count_std"], "threshold": r["threshold"]}, indent=2) + "\n")
    report = {"arm": "time_gru, our camera's look", "split": "phase3", "converted": str(args.converted),
              "start": str(args.start), "epochs": args.epochs, "learning_rate": args.lr, "versions": args.versions,
              "keep_min": KEEP_MIN, "validation_look": LOOK_VAL, "training": train_seq, "validation": val_seq,
              "runs": runs}
    if all("thin-gru look" in r for r in runs):
        comp = {}
        for cond in ("recorded", "look"):
            for metric in ("auc", "recall", "fa_per_min"):
                a = np.array([r[f"thin {cond}"][metric] for r in runs])
                b = np.array([r[f"thin-gru {cond}"][metric] for r in runs])
                c = np.array([r[f"start {cond}"][metric] for r in runs])
                comp[f"{cond} {metric}"] = {"start": float(c.mean()), "thin_gru": float(b.mean()), "look_gru": float(a.mean()),
                                            "look_minus_thin": float((a - b).mean()),
                                            "std": float((a - b).std(ddof=1)) if len(a) > 1 else None,
                                            "look_higher": int((a > b).sum())}
        report["against_thin_gru"] = comp
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report.get("against_thin_gru", {}), indent=1))


def _check():
    """Bursts keep about the asked share of time on; runs keep the ON share and raise the packet ON spread."""
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 500, 20_000))
    p = (rng.random(len(t)) < 0.46).astype(np.float32)
    share = np.mean([burst_keep(t, 160.0, 90.0, rng).mean() for _ in range(200)])   # one window holds ~2 cycles
    assert 0.55 < share < 0.73, share                   # expected on share 160 / 250 = 0.64
    tt, pp, _, _ = look(t, p, t, t, rng, 1.0, None, 8)
    assert abs(pp.mean() - 0.46) < 0.05 and len(tt) == len(t)
    spread = lambda q: np.array([q[i:i + 4].mean() for i in range(0, len(q) - 4, 4)]).std()
    assert spread(pp) > spread(p) + 0.1, (spread(p), spread(pp))
    print(f"ok: bursts keep {share:.2f} of events at on 160 / off 90 ms; runs keep ON share {pp.mean():.2f} and raise "
          f"4-event packet ON spread {spread(p):.2f} -> {spread(pp):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", type=Path, default=START)
    ap.add_argument("--control", type=Path, default=Path("runs/silky-t1/thin-gru"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--versions", type=int, default=VERSIONS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--sequences", type=int)
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.converted is None or args.out is None:
        ap.error("--converted and --out are required")
    run(args)


if __name__ == "__main__":
    main()
