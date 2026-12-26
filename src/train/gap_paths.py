"""Why packet deletion hurts: change one cause, or one input path, at a time. No retraining.

python -m src.train.gap_paths --model gru --out runs/fair-2026-12-26/gap_paths_gru.json

Packets are deleted exactly as in rate_shift.py (seed 0). Three parts:

causes  Deletion changes three things. Each is switched separately (8 combinations):
          sequence  the deleted packets are gone, or all packets stay
          gaps      longer (time since the last surviving packet), or the original ones
          count     recomputed from the survivors, or the original one
        When the sequence stays whole and the gaps are longer, a deleted packet's gap is also the
        time since the last survivor before it.
paths   Deleted sequence, reduced count. Each network path gets longer or original gaps (every subset).
fix     Deleted sequence, reduced count, longer gaps limited to the 99th percentile, or to the
        maximum, of the gaps in the training windows.
inside  Gate values and hidden states on the same windows, complete against deleted.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from src.count_matched import both_aucs, matched_pairs
from src.data.cnn_windows import load_splits
from src.data.event_packets import MAX_PACKETS, load_packets
from src.data.packet_drop import packet_sizes
from src.data.window_cache import load_set
from src.models.packet_models import PACKET_ARMS
from src.train.cnn import SEEDS

RATES = (0.5, 0.9)
MODELS = {"gru": ("time_gru", "runs/phase3-2026-11-24/lr0.01", ("reset", "update", "candidate")),
          "lstm": ("time_lstm", "runs/phase3-2026-11-24/lr0.01", ("input", "forget", "cell", "output")),
          "mmcfc": ("time_mmcfc", "runs/phase3-cfc-2026-11-25/lr0.003", ("time_gate", "cfc_input", "lstm"))}


def deletions(packets, log_count, rate, seed=0):
    """(keep mask, longer gap for every packet, surviving count) per window; same draws as packet_drop.drop_all."""
    rng = np.random.default_rng(seed)
    out = []
    for p, c in zip(packets, log_count, strict=True):
        n_events = np.expm1(c).round()
        keep = rng.random(len(p)) >= rate
        if not keep.any():
            keep[rng.integers(len(p))] = True
        ends = np.cumsum(p[:, 0].astype(np.float64))
        survivor_end = np.where(keep, ends, 0.0)
        last = np.concatenate(([0.0], np.maximum.accumulate(survivor_end)[:-1]))
        out.append((keep, (ends - last).astype(np.float32), float(packet_sizes(n_events, len(p))[keep].sum())))
    return out


def pad(rows):
    out = np.zeros((len(rows), MAX_PACKETS), dtype=np.float32)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return torch.from_numpy(out)


def forward(kind, model, on, gaps, mask, count):
    """The model's own maths with a separate log gap per path. Returns scores, states and gate values."""
    H = model.gru.hidden_size if kind == "gru" else model.lstm.hidden_size
    h = on.new_zeros(len(on), H)
    c = torch.zeros_like(h)
    states, gates = [], []
    if kind != "mmcfc":
        cell = model.gru if kind == "gru" else model.lstm
        wi, bi = cell.weight_ih_l0.chunk(len(gaps)), cell.bias_ih_l0.chunk(len(gaps))
        # each path's input term for all packets at once
        inputs = [g.unsqueeze(-1) * w[:, 0] + on.unsqueeze(-1) * w[:, 1] + b for g, w, b in zip(gaps, wi, bi)]
        wh, bh = cell.weight_hh_l0, cell.bias_hh_l0
    for t in range(on.shape[1]):
        if kind == "gru":
            hr, hz, hn = (h @ wh.T + bh).chunk(3, 1)
            r, z = torch.sigmoid(inputs[0][:, t] + hr), torch.sigmoid(inputs[1][:, t] + hz)
            h = (1 - z) * torch.tanh(inputs[2][:, t] + r * hn) + z * h
            gates.append(z)
        elif kind == "lstm":
            hi, hf, hg, ho = (h @ wh.T + bh).chunk(4, 1)
            f = torch.sigmoid(inputs[1][:, t] + hf)
            c = f * c + torch.sigmoid(inputs[0][:, t] + hi) * torch.tanh(inputs[2][:, t] + hg)
            h = torch.sigmoid(inputs[3][:, t] + ho) * torch.tanh(c)
            gates.append(f)
        else:
            gate_gap, cfc_gap, lstm_gap = (g[:, t] for g in gaps)
            h, c = model.lstm(torch.stack((lstm_gap, on[:, t]), 1), (h, c))
            k = model.cell
            zz = torch.tanh(k.backbone(torch.cat((torch.stack((cfc_gap, on[:, t]), 1), h), 1)))
            g = torch.sigmoid(-k.a(zz) * gate_gap.unsqueeze(1) + k.b(zz))
            h = torch.tanh(k.f1(zz)) * g + torch.tanh(k.f2(zz)) * (1 - g)
            gates.append(g)
        states.append(h)
    states = torch.stack(states, 1)
    return model.readout(states, mask, count), states, torch.stack(gates, 1)


@torch.no_grad()
def score(kind, models, on, gaps, length, count):
    """Scores [models, windows]. gaps: one tensor of ms per path."""
    out = torch.empty(len(models), len(on))
    logs = {id(g): torch.log1p(g) for g in gaps}
    for index in torch.argsort(length).split(256):
        n = int(length[index].max())
        mask = torch.arange(n)[None] < length[index][:, None]
        batch = [logs[id(g)][index, :n] for g in gaps]
        for m, model in enumerate(models):
            if all(g is gaps[0] for g in gaps):    # one gap everywhere: the model's own forward, which is faster
                out[m, index] = model(batch[0], torch.stack((batch[0], on[index, :n]), -1), mask, count[index])
            else:
                out[m, index] = forward(kind, model, on[index, :n], batch, mask, count[index])[0]
    return out.numpy()


@torch.no_grad()
def inside(kind, models, paths, full, cut, keeps, labels):
    """Per seed: gate mean and share near 0 or 1, and how far survivors' hidden states move after deletion.

    Drift is the RMS change of the state at each surviving packet, in units of the RMS spread of the complete-window states."""
    report = {name: {k: [] for k in ("gate_mean", "gate_near_0_or_1", "drift_drone", "drift_background")} for name in cut}
    report["complete"] = {"gate_mean": [], "gate_near_0_or_1": []}
    for model in models:
        sums = {name: np.zeros(3) for name in (*cut, "complete")}
        moved = {name: np.zeros((2, 2)) for name in cut}
        square, first, count_states = 0.0, 0.0, 0
        for index in torch.arange(len(labels)).split(256):
            def run(store):
                on, gaps, length, count = store
                n = int(length[index].max())
                mask = torch.arange(n)[None] < length[index][:, None]
                _, states, gate = forward(kind, model, on[index, :n], [torch.log1p(gaps[0][index, :n])] * paths, mask, count[index])
                return states[mask], gate[mask]
            base, gate = run(full)
            kept = torch.from_numpy(np.concatenate([keeps[i] for i in index.tolist()]))
            drone = torch.from_numpy(np.concatenate([np.full(int(keeps[i].sum()), labels[i]) for i in index.tolist()]))
            square += float((base ** 2).sum()); first = first + base.sum(0); count_states += len(base)
            for name, g in (("complete", gate), *((name, None) for name in cut)):
                if g is None:
                    states, g = run(cut[name])
                    change = ((states - base[kept]) ** 2).sum(1)
                    for side in (0, 1):
                        moved[name][side] += (float(change[drone == bool(side)].sum()), int((drone == bool(side)).sum()))
                sums[name] += (float(g.sum()), float(((g < 0.05) | (g > 0.95)).sum()), g.numel())
        spread = square / count_states - float(((first / count_states) ** 2).sum())
        for name, (total, near, n) in sums.items():
            report[name]["gate_mean"].append(total / n)
            report[name]["gate_near_0_or_1"].append(near / n)
        for name in cut:
            for side, label in enumerate(("drift_background", "drift_drone")):
                report[name][label].append(float(np.sqrt(moved[name][side][0] / moved[name][side][1] / spread)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--smoke", type=int, default=0, help="score only every Nth window, to test the code")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(args.threads)
    arm, runs, paths = MODELS[args.model]
    train_seq, val_seq = load_splits("phase3")
    train_packets, train_count, _, _ = load_packets(train_seq)
    mean, std = train_count.mean(), train_count.std()
    train_gaps = np.concatenate([p[:, 0] for p in train_packets])
    limits = {"p99": float(np.percentile(train_gaps, 99)), "max": float(train_gaps.max())}
    del train_packets, train_gaps
    packets, log_count, y, _ = load_packets(val_seq)
    pairs = matched_pairs(*load_set(val_seq))
    models = []
    for seed in SEEDS:
        model = PACKET_ARMS[arm][2](2)
        model.load_state_dict(torch.load(Path(runs) / arm / f"seed_{seed}.pt", map_location="cpu"))
        models.append(model.eval())
    chosen = np.arange(len(packets))
    if args.smoke:
        chosen = chosen[::args.smoke]
        models = models[:1]
    normal = lambda c: torch.from_numpy(((np.asarray(c, dtype=np.float32) - mean) / std).astype(np.float32))
    full_on, full_gap = pad([packets[i][:, 1] for i in chosen]), pad([packets[i][:, 0] for i in chosen])
    full_length, full_count = torch.tensor([len(packets[i]) for i in chosen]), normal(log_count[chosen])
    report = {"model": arm, "runs": runs, "paths": paths, "smoke": args.smoke, "gap_limits_ms": limits,
              "matched_pairs": len(pairs[0]), "rates": {}}

    def aucs(scores):
        if args.smoke:
            a = [both_aucs(s, y[chosen], (np.flatnonzero(y[chosen]), np.flatnonzero(~y[chosen]))) for s in scores]
        else:
            a = [both_aucs(s, y, pairs) for s in scores]
        return {k: [r[k] for r in a] for k in a[0]}

    n_paths = len(paths)
    report["complete"] = aucs(score(args.model, models, full_on, [full_gap] * n_paths, full_length, full_count))
    for rate in RATES:
        cuts = deletions(packets, log_count, rate)
        cuts = [cuts[i] for i in chosen]
        kept = [k for k, _, _ in cuts]
        cut_on = pad([packets[i][k, 1] for i, k in zip(chosen, kept)])
        cut_length = torch.tensor([int(k.sum()) for k in kept])
        cut_count = normal(np.log1p([c for _, _, c in cuts]))
        gap = {("cut", "longer"): pad([g[k] for k, g, _ in cuts]),
               ("cut", "original"): pad([packets[i][k, 0] for i, k in zip(chosen, kept)]),
               ("whole", "longer"): pad([g for _, g, _ in cuts]), ("whole", "original"): full_gap}
        part = report["rates"][str(rate)] = {"causes": {}, "paths": {}, "fix": {}}
        for sequence, gaps, count in itertools.product(("whole", "cut"), ("original", "longer"), ("original", "reduced")):
            on, length = (cut_on, cut_length) if sequence == "cut" else (full_on, full_length)
            part["causes"][f"sequence={sequence} gaps={gaps} count={count}"] = aucs(score(
                args.model, models, on, [gap[sequence, gaps]] * n_paths, length, cut_count if count == "reduced" else full_count))
        for longer in itertools.product((False, True), repeat=n_paths):
            use = [gap["cut", "longer" if on else "original"] for on in longer]
            name = "+".join(p for p, on in zip(paths, longer) if on) or "none"
            part["paths"][f"longer in {name}"] = aucs(score(args.model, models, cut_on, use, cut_length, cut_count))
        for name, limit in limits.items():
            part["fix"][name] = aucs(score(args.model, models, cut_on, [gap["cut", "longer"].clamp(max=limit)] * n_paths,
                                           cut_length, cut_count))
        part["inside"] = inside(args.model, models, n_paths, (full_on, [full_gap], full_length, full_count),
                                {"deleted, longer gaps": (cut_on, [gap["cut", "longer"]], cut_length, cut_count),
                                 "deleted, original gaps": (cut_on, [gap["cut", "original"]], cut_length, cut_count)},
                                kept, y[chosen])
        print(f"{arm} rate {rate}: done", flush=True)

    # The all-longer case is rate_shift.py's test, so it has to reproduce the saved numbers.
    if not args.smoke:
        saved = json.loads((Path(runs) / "rate_shift.json").read_text())["arms"][arm]
        for rate in RATES:
            here = report["rates"][str(rate)]["causes"]["sequence=cut gaps=longer count=reduced"]["auc"]
            report["rates"][str(rate)]["largest_difference_from_rate_shift"] = float(np.abs(np.subtract(here, saved[str(rate)]["auc"])).max())
            assert report["rates"][str(rate)]["largest_difference_from_rate_shift"] < 1e-3, (rate, here, saved[str(rate)]["auc"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
