"""Overnight experiments E2-E7 and E10 of docs/PLAN_overnight_2026-11-29.md (settings fixed there).

python -m src.finder_fusion cache                 # E2: CNN boxes + packets, out-of-fold on training, and validation
python -m src.finder_fusion train --arm retrain   # E6 (also --arm finetune)
python -m src.finder_fusion score --out FILE      # E3-E5, E6 and E10 scorers, both votes, 1 and 3 boxes
python -m src.finder_fusion misses --out FILE     # E7

Proposals, packets, hit rule and metrics are those of src/finder_gru.py; `score` checks that its
metric reproduces finder_gru.summarise exactly.
"""

import argparse
import functools
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import finder_cnn, finder_gru
from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.event_packets import load_packets
from src.models.packet_models import PACKET_ARMS
from src.phase1_multiseq import tune_threshold
from src.train.cnn import BATCH_SIZE, SEEDS
from src.train.event_detector_folds import folds
from src.train.packets import batch, predict, tensors
from src.train.recurrent import CLIP

CACHE = Path("runs/finder-fusion-cache")
FOLDS = Path("runs/fred-detector-phase3-folds")
DETECTOR = Path("runs/fred-detector-phase3")
GRU = Path("runs/phase3-2026-11-24/lr0.01/time_gru")
MMCFC = Path("runs/phase3-cfc-2026-11-25/lr0.003/time_mmcfc")
E6 = Path("runs/finder-fusion-gru")
E6_ARMS = {"retrain": (40, 0.01), "finetune": (10, 0.001)}   # epochs, learning rate
RADIUS_PX = 64


# ---------------------------------------------------------------- E2: cache
def cache():
    CACHE.mkdir(parents=True, exist_ok=True)
    finder_cnn.load_events = functools.lru_cache(maxsize=1)(finder_cnn.load_events)  # shared by the 5 seeds
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jobs = [("val", name, DETECTOR) for name in load_splits("phase3")[1]]
    jobs += [("train_oof", name, FOLDS / f"fold_{k}") for k, part in enumerate(folds()) for name in part]
    store = {(kind, s): ([], [], []) for kind in ("val", "train_oof") for s in SEEDS}
    models = {}
    for kind, name, run_dir in jobs:
        for s in SEEDS:
            if (run_dir, s) not in models:
                models[(run_dir, s)] = finder_cnn.load_detector(run_dir, s).to(device)
            m = models[(run_dir, s)]
            run = lambda n, ev, tracks: finder_cnn.run_sequence(n, ev, tracks, m, 3, finder_cnn.window_proposals(ev, m, device))
            res, packets, counts = finder_gru.proposals(name, run)
            packets = [q[:, :2].copy() for q in packets]       # every packet arm here uses the "time" columns 0 and 1
            for part, value in zip(store[(kind, s)], (res, packets, counts)):
                part.append(value)
        print(f"{kind} {name}: {len(res['cands'])} proposals (seed 4)", flush=True)
    for (kind, s), value in store.items():
        (CACHE / f"{kind}_seed{s}.pkl").write_bytes(pickle.dumps(value))
    # Phase 1 finder on validation (no learned weights: one set for every seed)
    prm = json.loads((finder.OUT / "phase1_find_params.json").read_text())
    run = lambda n, ev, tracks: finder.run_sequence(n, prm, ev=ev[:3], tracks=tracks)
    value = ([], [], [])
    for name in load_splits("phase3")[1]:
        res, packets, counts = finder_gru.proposals(name, run)
        for part, v in zip(value, (res, [q[:, :2].copy() for q in packets], counts)):
            part.append(v)
    (CACHE / "val_phase1.pkl").write_bytes(pickle.dumps(value))


def load_set(kind, seed=None, boxes=3):
    """(results, flat packets, flat log counts, hit) for one cached set, cut to `boxes` per window."""
    results, packets, counts = pickle.loads((CACHE / (f"{kind}_seed{seed}.pkl" if seed is not None else f"{kind}.pkl")).read_bytes())
    out_r, out_p, out_c = [], [], []
    for res, pk, ct in zip(results, packets, counts):
        w = res["cands"][:, 0].astype(int)
        rank = np.arange(len(w)) - np.searchsorted(w, w)    # proposals are stored best first within a window
        keep = rank < boxes
        out_r.append({**res, "cands": res["cands"][keep]})
        out_p.extend(p for p, k in zip(pk, keep) if k)
        out_c.append(ct[keep])
    return out_r, out_p, np.concatenate(out_c), np.concatenate([r["cands"][:, 8] >= 0 for r in out_r])


def split_like(results, values):
    return np.split(values, np.cumsum([len(r["cands"]) for r in results])[:-1])


# ---------------------------------------------------------------- votes and metrics
def any_vote(c, alarm):
    return finder_gru.vote(c[:, 0].astype(int), alarm)


def spatial_vote(c, alarm, k=2, n=3):
    """E5: alarm now, and alarms near this box (64 px per window of lag) in at least k of the previous n windows."""
    w = c[:, 0].astype(int)
    cx, cy = (c[:, 1] + c[:, 3]) / 2, (c[:, 2] + c[:, 4]) / 2
    by_window = {}
    for i in np.flatnonzero(alarm):
        by_window.setdefault(w[i], []).append(i)
    out = np.zeros(len(c), dtype=bool)
    for i in np.flatnonzero(alarm):
        support = sum(any(np.hypot(cx[j] - cx[i], cy[j] - cy[i]) <= RADIUS_PX * lag for j in by_window.get(w[i] - lag, ()))
                      for lag in range(1, n + 1))
        out[i] = support >= k
    return out


def summarise(results, scores, threshold, voter):
    """finder_gru.summarise with the vote as a parameter."""
    det = det_v = gt_total = false = false_v = 0
    minutes = 0.0
    for res, s in zip(results, scores):
        c = res["cands"]
        alarm = s > threshold
        confirmed = voter(c, alarm)
        hit = c[:, 8] >= 0
        minutes += res["minutes"]
        false += int((alarm & ~hit).sum())
        false_v += int((confirmed & ~hit).sum())
        by_window = {}
        for w, a, v, d in zip(c[hit, 0].astype(int), alarm[hit], confirmed[hit], c[hit, 8].astype(int)):
            got = by_window.setdefault((w, d), [False, False])
            got[0] |= bool(a)
            got[1] |= bool(v)
        for (w, i, *_rest) in res["gt"]:
            gt_total += 1
            a, v = by_window.get((int(w), int(i)), (False, False))
            det += a
            det_v += v
    return {"recall": det / gt_total, "false_per_min": false / minutes,
            "recall_voted": det_v / gt_total, "false_per_min_voted": false_v / minutes}


def both_votes(results, scores, threshold):
    plain = summarise(results, split_like(results, scores), threshold, any_vote)
    spatial = summarise(results, split_like(results, scores), threshold, spatial_vote)
    return {**plain, "recall_spatial": spatial["recall_voted"], "false_per_min_spatial": spatial["false_per_min_voted"],
            "threshold": float(threshold)}


# ---------------------------------------------------------------- models
@functools.cache
def fred_stats():
    _, count, _, _ = load_packets(load_splits("phase3")[0])
    return float(count.mean()), float(count.std())


def scores_of(arm, run_dir, seed, packets, counts, stats=None):
    feature_set, constant_gap, build = PACKET_ARMS[arm]
    model = build(2)
    model.load_state_dict(torch.load(run_dir / f"seed_{seed}.pt", map_location="cpu"))
    return predict(model, tensors(packets, counts, feature_set, constant_gap, stats or fred_stats()))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_logistic(x, y):
    """Unpenalised logistic regression by L-BFGS -> function mapping features to logits."""
    mean, std = x.mean(0), x.std(0)
    xt = torch.from_numpy((x - mean) / std).double()
    yt = torch.from_numpy(y.astype(np.float64))
    w = torch.zeros(x.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(xt @ w[1:] + w[0], yt)
        loss.backward()
        return loss
    opt.step(closure)
    coef = w.detach().numpy()
    return lambda z: ((z - mean) / std) @ coef[1:] + coef[0], coef.tolist()


# ---------------------------------------------------------------- E6: train the GRU on CNN boxes
def train(arm):
    epochs, lr = E6_ARMS[arm]
    out = E6 / arm
    out.mkdir(parents=True, exist_ok=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    feature_set, constant_gap, build = PACKET_ARMS["time_gru"]
    meta = {"arm": arm, "epochs": epochs, "learning_rate": lr, "device": device, "trained_on": "train_oof, 3 boxes", "runs": []}
    for seed in SEEDS:
        _, packets, counts, hit = load_set("train_oof", seed, 3)
        stats = (float(counts.mean()), float(counts.std())) if arm == "retrain" else fred_stats()
        store = tensors(packets, counts, feature_set, constant_gap, stats)
        targets = torch.from_numpy(hit.astype(np.float32))
        torch.manual_seed(seed)
        model = build(2)
        if arm == "finetune":
            model.load_state_dict(torch.load(GRU / f"seed_{seed}.pt", map_location="cpu"))
        model.to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=((len(targets) - targets.sum()) / targets.sum()).to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        losses = []
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            for index in torch.randperm(len(targets)).split(BATCH_SIZE):
                inputs = [v.to(device) for v in batch(store, index)]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(*inputs), targets[index].to(device))
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
                total += loss.item() * len(index)
            losses.append(total / len(targets))
            if not np.isfinite(losses[-1]):
                raise FloatingPointError(f"{arm} seed {seed}: non-finite loss")
            print(f"{arm} seed {seed} epoch {epoch}/{epochs}: loss {losses[-1]:.4f}", flush=True)
        torch.save({n: v.cpu() for n, v in model.state_dict().items()}, out / f"seed_{seed}.pt")
        meta["runs"].append({"seed": seed, "count_mean": stats[0], "count_std": stats[1], "losses": losses,
                             "training_proposals": int(len(targets)), "training_hits": int(targets.sum())})
        (out / "results.json").write_text(json.dumps(meta, indent=2) + "\n")


# ---------------------------------------------------------------- E3-E5, E6, E10: score
def score(out):
    report = {"plan": "docs/PLAN_overnight_2026-11-29.md", "by_boxes": {}}
    gru_meta = {r["seed"]: r for r in json.loads((GRU / "results.json").read_text())["runs"]}
    cfc_meta = {r["seed"]: r for r in json.loads((MMCFC / "results.json").read_text())["runs"]}
    e6 = {arm: {r["seed"]: r for r in json.loads((E6 / arm / "results.json").read_text())["runs"]}
          for arm in E6_ARMS if (E6 / arm / "results.json").is_file()}
    checked = False
    for boxes in (1, 3):
        table = {}
        for seed in SEEDS:
            tr, tr_p, tr_c, tr_hit = load_set("train_oof", seed, boxes)
            va, va_p, va_c, va_hit = load_set("val", seed, boxes)
            prob = lambda rs: np.concatenate([r["cands"][:, 5] for r in rs])
            g_tr = scores_of("time_gru", GRU, seed, tr_p, tr_c)
            g_va = scores_of("time_gru", GRU, seed, va_p, va_c)
            if not checked:     # the parameterised metric must equal finder_gru's
                ref = finder_gru.summarise(va, split_like(va, g_va), gru_meta[seed]["threshold"])
                mine = summarise(va, split_like(va, g_va), gru_meta[seed]["threshold"], any_vote)
                assert all(np.isclose(ref[k], mine[k]) for k in mine), (ref, mine)
                checked = True
            c_tr, c_va = logit(prob(tr)), logit(prob(va))
            fuse, coef = fit_logistic(np.stack([g_tr, c_tr], 1), tr_hit)
            f_tr, f_va = fuse(np.stack([g_tr, c_tr], 1)), fuse(np.stack([g_va, c_va], 1))
            rows = {
                "baseline": (g_va, gru_meta[seed]["threshold"]),
                "E3 recalibrated": (g_va, tune_threshold(g_tr[~tr_hit])),
                "CNN only": (c_va, tune_threshold(c_tr[~tr_hit])),
                "E4 fusion": (f_va, tune_threshold(f_tr[~tr_hit])),
                "E10 mmcfc": (scores_of("time_mmcfc", MMCFC, seed, va_p, va_c), cfc_meta[seed]["threshold"]),
            }
            for arm, runs in e6.items():
                stats = (runs[seed]["count_mean"], runs[seed]["count_std"])
                rows[f"E6 {arm}"] = (scores_of("time_gru", E6 / arm, seed, va_p, va_c, stats),
                                     tune_threshold(scores_of("time_gru", E6 / arm, seed, tr_p, tr_c, stats)[~tr_hit]))
            for name, (s, thr) in rows.items():
                entry = {"auc": float(finder_gru.phase1.auc(s[va_hit], s[~va_hit])), **both_votes(va, s, thr)}
                if name == "E4 fusion":
                    entry["coef"] = coef
                table.setdefault(name, []).append(entry)
            print(f"{boxes} boxes, seed {seed} done", flush=True)
        report["by_boxes"][boxes] = table
    # Phase 1 finder, 1 box: baseline GRU and CfC, both votes
    va, va_p, va_c, va_hit = load_set("val_phase1", None, 1)
    table = {}
    for seed in SEEDS:
        for name, arm, run_dir, meta in (("baseline", "time_gru", GRU, gru_meta), ("E10 mmcfc", "time_mmcfc", MMCFC, cfc_meta)):
            s = scores_of(arm, run_dir, seed, va_p, va_c)
            table.setdefault(name, []).append({"auc": float(finder_gru.phase1.auc(s[va_hit], s[~va_hit])),
                                               **both_votes(va, s, meta[seed]["threshold"])})
    report["phase1_1box"] = table
    out.write_text(json.dumps(report, indent=1) + "\n")
    show(report)


def show(report):
    keys = ("auc", "recall", "false_per_min", "recall_voted", "false_per_min_voted", "recall_spatial", "false_per_min_spatial")
    sections = [(f"CNN, {b} box(es)", t) for b, t in report["by_boxes"].items()] + [("Phase 1, 1 box", report["phase1_1box"])]
    for title, table in sections:
        print(f"== {title}  (mean ± std over seeds; paired difference to baseline for voted recall / voted false per min)")
        base = table["baseline"]
        for name, seeds in table.items():
            cells = "  ".join(f"{k.replace('false_per_min', 'fpm')} {np.mean([s[k] for s in seeds]):.3f}±{np.std([s[k] for s in seeds], ddof=1):.3f}" for k in keys)
            d_r = [s["recall_voted"] - b["recall_voted"] for s, b in zip(seeds, base)]
            d_f = [s["false_per_min_voted"] - b["false_per_min_voted"] for s, b in zip(seeds, base)]
            print(f"  {name:16} {cells}  | Δ {np.mean(d_r):+.3f}±{np.std(d_r, ddof=1):.3f} / {np.mean(d_f):+.2f}±{np.std(d_f, ddof=1):.2f}")


# ---------------------------------------------------------------- E13: grow small boxes for the GRU's input only
MIN_SIDE_PX = 48


def grown(box):
    """Grow each side shorter than MIN_SIDE_PX symmetrically to MIN_SIDE_PX, clipped to the sensor."""
    out = np.array(box, float)
    for lo, hi, limit in ((0, 2, finder.WIDTH), (1, 3, finder.HEIGHT)):
        extra = max(MIN_SIDE_PX - (out[hi] - out[lo]), 0) / 2
        out[lo], out[hi] = max(out[lo] - extra, 0), min(out[hi] + extra, limit)
    return out


def grow(out):
    meta = {r["seed"]: r for r in json.loads((GRU / "results.json").read_text())["runs"]}
    names = load_splits("phase3")[1]
    table = {1: {"baseline": [], "E13 grown": []}, 3: {"baseline": [], "E13 grown": []}}
    cached = {s: pickle.loads((CACHE / f"val_seed{s}.pkl").read_bytes())[0] for s in SEEDS}   # finder results only
    rebuilt = {s: [] for s in SEEDS}            # per seed: per recording (packets, log counts) from grown boxes
    for i, name in enumerate(names):
        x, y, t, p = finder_cnn.load_events(name)
        for s in SEEDS:
            res = cached[s][i]
            assert res["name"] == name
            pk, ct = [], []
            for row in res["cands"]:
                w0 = int(res["win_starts"][int(row[0])])
                x1, y1, x2, y2 = grown(row[1:5])
                i0, i1 = np.searchsorted(t, [w0, w0 + finder.WIN_US])
                xs, ys = x[i0:i1], y[i0:i1]
                inside = (xs >= x1) & (xs < x2) & (ys >= y1) & (ys < y2)
                tt = (t[i0:i1][inside] - w0) / 1000.0
                pk.append(finder_gru.packets_from_events(tt, p[i0:i1][inside], ((xs[inside] - x1) / max(x2 - x1, 1)).astype(np.float32),
                                                         ((ys[inside] - y1) / max(y2 - y1, 1)).astype(np.float32))[:, :2].copy())
                ct.append(int(inside.sum()))
            rebuilt[s].append((pk, np.log1p(np.array(ct, dtype=np.float32))))
        print(f"{name} rebuilt", flush=True)
    for s in SEEDS:
        for boxes in (1, 3):
            va, va_p, va_c, va_hit = load_set("val", s, boxes)
            keep = []
            for res in cached[s]:                 # same cut as load_set, to pick the grown packets of the kept boxes
                w = res["cands"][:, 0].astype(int)
                keep.append(np.arange(len(w)) - np.searchsorted(w, w) < boxes)
            g_p = [q for (pk, _), k in zip(rebuilt[s], keep) for q, kk in zip(pk, k) if kk]
            g_c = np.concatenate([ct[k] for (_, ct), k in zip(rebuilt[s], keep)])
            for name, (pk, ct) in (("baseline", (va_p, va_c)), ("E13 grown", (g_p, g_c))):
                sc = scores_of("time_gru", GRU, s, pk, ct)
                table[boxes][name].append({"auc": float(finder_gru.phase1.auc(sc[va_hit], sc[~va_hit])),
                                           **both_votes(va, sc, meta[s]["threshold"])})
    report = {"plan": "docs/PLAN_overnight_2026-11-29.md E13", "min_side_px": MIN_SIDE_PX, "by_boxes": table, "phase1_1box": {}}
    out.write_text(json.dumps(report, indent=1) + "\n")
    for boxes, t in table.items():
        for k in ("auc", "recall_voted", "false_per_min_voted", "recall_spatial", "false_per_min_spatial"):
            d = np.array([g[k] for g in t["E13 grown"]]) - np.array([b[k] for b in t["baseline"]])
            print(f"{boxes} box(es) {k:22} baseline {np.mean([b[k] for b in t['baseline']]):.3f}  grown "
                  f"{np.mean([g[k] for g in t['E13 grown']]):.3f}  paired {d.mean():+.3f} ± {d.std(ddof=1):.3f} ({(d > 0).sum()}/5 higher)")


# ---------------------------------------------------------------- E7: misses
def misses(out):
    gru_meta = {r["seed"]: r for r in json.loads((GRU / "results.json").read_text())["runs"]}
    report = {}
    for finder_name in ("cnn", "phase1"):
        rows = []
        for seed in SEEDS:
            va, va_p, va_c, va_hit = load_set("val", seed, 1) if finder_name == "cnn" else load_set("val_phase1", None, 1)
            s = scores_of("time_gru", GRU, seed, va_p, va_c)
            accept = s > gru_meta[seed]["threshold"]
            c = np.concatenate([r["cands"] for r in va])
            cls = []
            for r in va:
                names = {(int(w), int(i)): k for (w, i, k, *_x) in r["gt"]}
                cls += [names.get((int(w), int(d)), "?") for w, d in zip(r["cands"][:, 0], r["cands"][:, 8])]
            cls = np.array(cls)
            area = (c[:, 3] - c[:, 1]) * (c[:, 4] - c[:, 2])
            rows.append({"accept": accept[va_hit], "cls": cls[va_hit], "area": area[va_hit],
                         "events": np.expm1(va_c[va_hit]), "prob": c[va_hit, 5]})
        result = {"hits_per_seed": [len(r["accept"]) for r in rows],
                  "accepted": [float(r["accept"].mean()) for r in rows], "by": {}}
        for key in ("cls", "area", "events", "prob"):
            if key == "prob" and finder_name == "phase1":
                continue
            if key == "cls":
                groups = sorted(set(np.concatenate([r["cls"] for r in rows])))
                masks = [[r["cls"] == g for r in rows] for g in groups]
                labels = groups
            else:
                edges = np.quantile(np.concatenate([r[key] for r in rows]), [0, 0.25, 0.5, 0.75, 1])
                masks = [[(r[key] >= lo) & ((r[key] < hi) if q < 3 else (r[key] <= hi)) for r in rows]
                         for q, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
                labels = [f"{lo:.4g}-{hi:.4g}" for lo, hi in zip(edges[:-1], edges[1:])]
            result["by"][key] = {lab: {"hits": int(sum(m.sum() for m in ms)),
                                       "accepted": float(np.mean([r["accept"][m].mean() for r, m in zip(rows, ms) if m.any()])),
                                       "std": float(np.std([r["accept"][m].mean() for r, m in zip(rows, ms) if m.any()], ddof=1))}
                                 for lab, ms in zip(labels, masks)}
        report[finder_name] = result
        print(f"== {finder_name}: GRU accepts {np.mean(result['accepted']):.3f} of {np.mean(result['hits_per_seed']):.0f} hits")
        for key, groups in result["by"].items():
            for lab, g in groups.items():
                print(f"  {key:7} {lab:24} hits {g['hits']:6}  accepted {g['accepted']:.3f} ± {g['std']:.3f}")
    out.write_text(json.dumps(report, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("cache", "train", "score", "misses", "grow"))
    parser.add_argument("--arm", choices=E6_ARMS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command in ("score", "misses", "grow"):
        if args.out is None or args.out.exists():
            parser.error("--out must be a new file")
    {"cache": cache, "train": lambda: train(args.arm), "score": lambda: score(args.out), "misses": lambda: misses(args.out),
     "grow": lambda: grow(args.out)}[args.command]()


if __name__ == "__main__":
    main()
