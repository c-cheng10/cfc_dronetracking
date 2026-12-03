"""Fine-tune time_gru with a second output, the blade-pass frequency, labelled by the FFT; otherwise exactly
src/train/thin_gru.py (converted FRED, events thinned, 10 epochs at 0.001 from the Phase 3 weights, seeds 0-4), so
runs/silky-t1/thin-gru is its control.

python -m src.train.freq_gru --check
python -m src.train.freq_gru --converted data/FRED_silky/t1 --out runs/silky-t1/freq-gru

Why: the drone/background label says only whether a window holds a drone. Asking the GRU also to say how fast the
blades pass pushes it to model the rotor rhythm in the packet timing, the physical signal, and the frequency labels
cost nothing: the FFT supplies them wherever it finds a clear peak, including on our own unlabelled flights later.

Labels: Phase 1's FFT of each window's box events (experiments/csv_silky/<root>/ columns score and peak_hz, built by
src/data/silky_training.py). A drone window whose peak prominence is at least MIN_PROMINENCE and whose peak lies in
150-1000 Hz gets the target log(peak Hz), standardised with the training labels' mean and std; every other window
(background, or no clear peak) has no frequency target. 9.0% of training windows are labelled (34% of drone windows),
median 324 Hz. Thinned versions of a window keep its label: removing events doesn't change the rotor speed.

Model: PacketGRU's pooled readout (mean and max of the hidden states, plus the log count) feeds the existing drone
logit and a new linear frequency output. Loss = BCE (as before) + LAMBDA x smooth L1 on the labelled windows' frequency.
LAMBDA = 1, fixed before any result. seed_N.pt holds only PacketGRU's weights, so src/live_demo.py --gru loads it
unchanged; seed_N_freq.pt holds the frequency head too.
Reported against thin-gru, paired by seed: AUC, recall and false alarms on validation as recorded and thinned to 15%,
and the frequency error (median |predicted / FFT - 1|) on labelled validation windows.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import phase1_fft as phase1
from src.data.cnn_windows import load_splits
from src.data.silky_training import converted
from src.models.packet_models import PACKET_ARMS
from src.phase1_multiseq import metrics, tune_threshold
from src.train.cnn import BATCH_SIZE, SEEDS
from src.train.recurrent import CLIP
from src.train.thin_gru import (COUNT_STATS, EPOCHS, KEEP_MIN, LEARNING_RATE, START, VAL_KEEP, VERSIONS, load_versions,
                                mixed_batch, stores, version)

MIN_PROMINENCE = 8.0
BAND = (150.0, 1000.0)
LAMBDA = 1.0


class FreqGRU(nn.Module):
    """time_gru plus a frequency output on the same pooled readout."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.freq = nn.Linear(base.readout.linear.in_features, 1)

    def forward(self, gap, features, mask, log_count):
        states, _ = self.base.gru(features)
        keep = mask.unsqueeze(-1)
        mean = (states * keep).sum(1) / keep.sum(1)
        peak = states.masked_fill(~keep, -torch.inf).amax(1)
        pooled = torch.cat((mean, peak, log_count.unsqueeze(1)), dim=1)
        return self.base.readout.linear(pooled).squeeze(1), self.freq(pooled).squeeze(1)


def freq_labels(sequences):
    """log Hz per window (NaN = no target), in load_versions' window order (the CSV's drone and active rows)."""
    out = []
    for s in sequences:
        with phase1.csv_path(s).open(newline="") as f:
            for r in csv.DictReader(f):
                if r["background_type"] not in {"drone", "active"}:
                    continue
                ok = r["label"] == "1" and float(r["score"]) >= MIN_PROMINENCE and BAND[0] <= float(r["peak_hz"]) <= BAND[1]
                out.append(np.log(float(r["peak_hz"])) if ok else np.nan)
    return np.array(out, np.float32)


@torch.no_grad()
def predict_both(model, store):
    model.eval()
    gap, data, length, count = store
    logits, freqs = torch.empty(len(length)), torch.empty(len(length))
    for index in torch.argsort(length).split(256):
        n = length[index]
        mask = torch.arange(int(n.max()))[None] < n[:, None]
        lg, fq = model(gap[index, :int(n.max())], data[index, :int(n.max())], mask, count[index])
        logits[index], freqs[index] = lg, fq
    return logits.numpy(), freqs.numpy()


def train_seed(seed, train, val, args):
    _, _, build = PACKET_ARMS["time_gru"]
    targets = torch.from_numpy(train["labels"].astype(np.float32))
    hz = torch.from_numpy(train["hz_std"])
    has = ~torch.isnan(hz)
    criterion = nn.BCEWithLogitsLoss(pos_weight=(len(targets) - targets.sum()) / targets.sum())
    torch.manual_seed(seed)
    pick = np.random.default_rng(1000 + seed)
    base = build(2)
    base.load_state_dict(torch.load(args.start / f"seed_{seed}.pt", map_location="cpu"))
    model = FreqGRU(base)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    losses, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for index in torch.randperm(len(targets)).split(BATCH_SIZE):
            choice = pick.integers(0, train["stores"][0].shape[0], len(index))
            optimizer.zero_grad(set_to_none=True)
            logit, freq = model(*mixed_batch(train["stores"], index, choice))
            loss = criterion(logit, targets[index])
            m = has[index]
            if m.any():
                loss = loss + args.weight * nn.functional.smooth_l1_loss(freq[m], hz[index][m])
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
    logit_train, _ = predict_both(model, version(train["stores"], 0))
    run["threshold"] = tune_threshold(logit_train[~train["labels"]])
    mean, std = train["hz_stats"]
    for cond in ("recorded", "thinned"):
        logit, freq = predict_both(model, val[cond])
        y = val["labels"]
        run[f"freq {cond}"] = metrics(logit[y], logit[~y], run["threshold"])
        lab = ~np.isnan(val["hz_log"])
        ratio = np.exp(freq[lab] * std + mean) / np.exp(val["hz_log"][lab])
        run[f"freq {cond}"]["freq_median_rel_error"] = float(np.median(np.abs(ratio - 1)))
        run[f"freq {cond}"]["freq_within_10pct"] = float(np.mean(np.abs(ratio - 1) <= 0.1))
    print(f"seed {seed}: AUC recorded {run['freq recorded']['auc']:.3f}, thinned {run['freq thinned']['auc']:.3f}; "
          f"frequency error median {run['freq recorded']['freq_median_rel_error']:.1%} recorded, "
          f"{run['freq thinned']['freq_median_rel_error']:.1%} thinned", flush=True)
    return run, model


def compare(runs, control_dir):
    control = {r["seed"]: r for r in json.loads((control_dir / "results.json").read_text())["runs"]}
    out = {}
    for cond in ("recorded", "thinned"):
        for metric in ("auc", "recall", "fa_per_min"):
            a = np.array([r[f"freq {cond}"][metric] for r in runs])
            b = np.array([control[r["seed"]][f"thin {cond}"][metric] for r in runs])
            d = a - b
            out[f"{cond} {metric}"] = {"freq_mean": float(a.mean()), "thin_gru_mean": float(b.mean()),
                                       "paired_diff_mean": float(d.mean()),
                                       "paired_diff_std": float(d.std(ddof=1)) if len(d) > 1 else None,
                                       "freq_higher": int((d > 0).sum())}
        out[f"{cond} frequency median error"] = float(np.mean([r[f"freq {cond}"]["freq_median_rel_error"] for r in runs]))
        out[f"{cond} frequency within 10%"] = float(np.mean([r[f"freq {cond}"]["freq_within_10pct"] for r in runs]))
    return out


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    with converted(args.converted):
        train_seq, val_seq = load_splits("phase3")
        if args.sequences:
            train_seq, val_seq = train_seq[:args.sequences], val_seq[:args.sequences]
        tp, tn, ty = load_versions(train_seq, VERSIONS, KEEP_MIN)
        vp, vn, vy = load_versions(val_seq, 2, 0.0, fixed_keep=VAL_KEEP)
        t_hz, v_hz = freq_labels(train_seq), freq_labels(val_seq)
    if len(t_hz) != len(ty) or len(v_hz) != len(vy):
        raise ValueError("frequency labels and windows are out of step")
    lab = t_hz[~np.isnan(t_hz)]
    mean, std = float(lab.mean()), float(lab.std())
    train = {"stores": stores(tp, tn), "labels": ty, "hz_std": (t_hz - mean) / std, "hz_stats": (mean, std)}
    vs = stores(vp, vn)
    val = {"recorded": version(vs, 0), "thinned": version(vs, 1), "labels": vy, "hz_log": v_hz}
    print(f"{len(ty):,} training windows, {int((~np.isnan(t_hz)).sum()):,} with a frequency label; "
          f"{len(vy):,} validation, {int((~np.isnan(v_hz)).sum()):,} labelled", flush=True)
    runs = []
    for seed in args.seeds:
        r, model = train_seed(seed, train, val, args)
        runs.append(r)
        torch.save(model.base.state_dict(), args.out / f"seed_{seed}.pt")
        torch.save(model.state_dict(), args.out / f"seed_{seed}_freq.pt")
    report = {"arm": "time_gru + blade frequency", "split": "phase3", "converted": str(args.converted),
              "start": str(args.start), "epochs": args.epochs, "learning_rate": args.lr, "weight": args.weight,
              "min_prominence": MIN_PROMINENCE, "band_hz": BAND, "hz_log_mean": mean, "hz_log_std": std,
              "versions": VERSIONS, "keep_min": KEEP_MIN, "validation_keep": VAL_KEEP,
              "training": train_seq, "validation": val_seq, "runs": runs}
    if (args.control / "results.json").is_file() and not args.sequences:
        report["against_thin_gru"] = compare(runs, args.control)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report.get("against_thin_gru", {}), indent=1))


def _check():
    """FreqGRU's drone output equals PacketGRU's on the same weights; its saved base loads into a plain PacketGRU."""
    _, _, build = PACKET_ARMS["time_gru"]
    torch.manual_seed(0)
    base = build(2)
    model = FreqGRU(base)
    gap, data = torch.rand(3, 7), torch.rand(3, 7, 2)
    mask = torch.arange(7)[None] < torch.tensor([7, 4, 2])[:, None]
    count = torch.rand(3)
    logit, freq = model(gap, data, mask, count)
    assert torch.allclose(logit, base(gap, data, mask, count), atol=1e-6) and freq.shape == (3,)
    plain = build(2)
    plain.load_state_dict(model.base.state_dict())
    assert torch.allclose(plain(gap, data, mask, count), logit, atol=1e-6)
    print("ok: the drone output is PacketGRU's; the saved base loads into a plain PacketGRU (live demo --gru)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", type=Path, default=START)
    ap.add_argument("--control", type=Path, default=Path("runs/silky-t1/thin-gru"))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--weight", type=float, default=LAMBDA)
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
