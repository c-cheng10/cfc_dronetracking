"""Fine-tune time_gru on converted FRED plus our own camera's windows from December 5's first flight, and test on
recordings it never trained on. Results and reasons: docs/RESULTS_ours_2026-12-05.md.

python -m src.train.ours_gru --check
python -m src.train.ours_gru --converted data/FRED_silky/t1 --out runs/silky-t1/ours-gru

Fixed before any result:
- Start: runs/silky-t1/thin-gru seed N (the thinned GRU, paired with the thinned CNN whose boxes are used here).
  10 epochs at 0.001, batch 128, gradient norm clipped at 1, last epoch kept, seeds 0-4: as src/train/thin_gru.py.
- FRED part: Phase 3 training windows of converted FRED, 4 versions thinned to U(0.1, 1), as thin_gru.
- Our part (windows from src/eval_ours.py's rows with the thinned CNN, runs/ours/thin.json and thin_dec5.json):
  drone = run 4's flight 1 (84.3-379.7 s) drone windows, the CNN's box when it is on the drone, else Max's label box;
  background = the CNN's boxes in run 2's background windows and run 4's before takeoff. Each of our windows is
  shown in all 4 versions as recorded (our events are already sparse). Our windows are repeated so they are about
  OUR_SHARE of the training draws.
- Held out, never trained on: run 4's flight 2 (725.1-782.9 s) drone windows and its background between the
  flights; run 3's (December 4) drone windows and its minute before takeoff. Drone windows are scored on the CNN's
  box when it is on the drone, as eval_ours_threshold does.
- Reported per seed, for the fine-tune and for its starting weights: AUC of held-out drone boxes against held-out
  background boxes; the threshold giving 1 false alarm per minute on the training background, with the held-out drone
  windows caught and the held-out background's alarms per minute at it; FRED validation AUC as recorded and thinned to
  15%, to see what the fine-tune costs on FRED. The saved threshold is thin_gru's rule (training FRED negatives), so
  src/live_demo.py can load the weights; for our camera use the 1-per-minute threshold in results.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.event_packets import packets_from_events
from src.data.silky_training import converted
from src.eval_ours import FLIGHTS_S, RUN2, RUN3, RUN4, TAKEOFF_LAST_W_END, events, on_drone
from src.event_kernels import box_events
from src.models.packet_models import PACKET_ARMS
from src.phase1_fft import auc
from src.phase1_multiseq import metrics
from src.train.cnn import SEEDS
from src.train.packets import predict
from src.train.thin_gru import (COUNT_STATS, EPOCHS, KEEP_MIN, LEARNING_RATE, VAL_KEEP, VERSIONS, load_versions, stores,
                                train_seed, version)

START = Path("runs/silky-t1/thin-gru")
ROWS = (Path("runs/ours/thin.json"), Path("runs/ours/thin_dec5.json"))
OUR_SHARE = 0.2
FA_PER_MIN = 1.0
F1, F2 = FLIGHTS_S[RUN4]


def our_windows(rows):
    """-> {split: [(rec, w0, box, label)]}. split: train, test_dec5, test_dec4; label 1 drone, 0 background."""
    out = {"train": [], "test_dec5": [], "test_dec4": []}
    for r in rows:
        a, b = r["w0"] / 1e6, r["w0"] / 1e6 + finder.WIN_US / 1e6
        on = r["cat"] == "drone" and on_drone(r["box"], r["label_box"])
        if r["rec"] == RUN4:
            if r["cat"] == "drone" and b <= F1[1]:
                out["train"].append((RUN4, r["w0"], r["box"] if on else r["label_box"], 1))
            elif r["cat"] == "drone" and a >= F2[0] and on:
                out["test_dec5"].append((RUN4, r["w0"], r["box"], 1))
            elif r["cat"] == "background" and r["box"] is not None:
                out["train" if b <= F1[0] else "test_dec5"].append((RUN4, r["w0"], r["box"], 0))
        elif r["rec"] == RUN2 and r["cat"] == "background" and r["box"] is not None:
            out["train"].append((RUN2, r["w0"], r["box"], 0))
        elif r["rec"] == RUN3:
            if on:
                out["test_dec4"].append((RUN3, r["w0"], r["box"], 1))
            elif r["cat"] == "background" and r["box"] is not None and b <= TAKEOFF_LAST_W_END:
                out["test_dec4"].append((RUN3, r["w0"], r["box"], 0))
    return out


def minutes(rows, split):
    """Background minutes behind each split (every background window, boxed or not)."""
    n = 0
    for r in rows:
        if r["cat"] != "background":
            continue
        b = r["w0"] / 1e6 + finder.WIN_US / 1e6
        if split == "train":
            n += r["rec"] == RUN2 or (r["rec"] == RUN4 and b <= F1[0])
        elif split == "test_dec5":
            n += r["rec"] == RUN4 and b > F1[0]
        else:
            n += r["rec"] == RUN3
    return n * finder.HOP_US / 60e6


def packetise(windows):
    """Our windows -> (packets, counts, labels), each window's events in its box, as src/live_demo.py's Pipeline."""
    packets, counts, labels, cache = [], [], [], {}
    for rec, w0, box, label in windows:
        if rec not in cache:
            cache.clear()
            cache[rec] = events(rec)
        x, y, p, t = cache[rec]
        a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
        box = np.minimum(np.asarray(box, float), [640, 480, 640, 480])
        tt, pp, xn, yn, _ = box_events(x[a:b], y[a:b], t[a:b], p[a:b], box, w0)
        packets.append(packets_from_events(tt, pp, xn, yn))
        counts.append(len(tt))
        labels.append(bool(label))
    return packets, np.array(counts, np.float32), np.array(labels, bool)


def ours_report(model, test, train_bg, train_bg_min):
    s_bg = predict(model, train_bg)
    k = int(FA_PER_MIN * train_bg_min)
    theta = float(np.sort(s_bg)[::-1][k])
    out = {"threshold_1_per_min_training_background": theta}
    for name, (store, y, bg_min) in test.items():
        s = predict(model, store)
        out[name] = {"auc": round(auc(s[y], s[~y]), 4), "caught": round(float((s[y] > theta).mean()), 4),
                     "alarms_per_min_background": round(float((s[~y] > theta).sum() / bg_min), 2),
                     "drone": int(y.sum()), "background_boxes": int((~y).sum()), "median_drone": round(float(np.median(s[y])), 2)}
    return out


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    rows = [r for path in ROWS for r in json.loads(path.read_text())["rows"]]
    wins = our_windows(rows)
    ours = {k: packetise(v) for k, v in wins.items()}
    op, on_, oy = ours["train"]
    print("our windows: " + ", ".join(f"{k} {int(v[2].sum())} drone / {int((~v[2]).sum())} background"
                                      for k, v in ours.items()), flush=True)
    with converted(args.converted):
        train_seq, val_seq = load_splits("phase3")
        if args.sequences:
            train_seq, val_seq = train_seq[:args.sequences], val_seq[:args.sequences]
        tp, tn, ty = load_versions(train_seq, VERSIONS, KEEP_MIN)
        vp, vn, vy = load_versions(val_seq, 2, 0.0, fixed_keep=VAL_KEEP)
    reps = max(1, round(OUR_SHARE / (1 - OUR_SHARE) * len(ty) / len(oy)))
    for v in range(VERSIONS):
        tp[v] = tp[v] + op * reps
        tn[v] = np.concatenate([tn[v], np.tile(on_, reps)])
    labels = np.concatenate([ty, np.tile(oy, reps)])
    train = {"stores": stores(tp, tn), "labels": labels}
    vs = stores(vp, vn)
    val = {"recorded": version(vs, 0), "thinned": version(vs, 1), "labels": vy}
    single = lambda p, n: version(stores([p], [n]), 0)
    train_bg = single([q for q, l in zip(op, oy) if not l], on_[~oy])
    test = {k: (single(ours[k][0], ours[k][1]), ours[k][2], minutes(rows, k)) for k in ("test_dec5", "test_dec4")}
    train_bg_min = minutes(rows, "train")
    print(f"{len(ty):,} FRED windows + {len(oy):,} ours x {reps} = {len(labels):,} per version; our share "
          f"{len(oy) * reps / len(labels):.2f}; training background {train_bg_min:.1f} min", flush=True)
    _, _, build = PACKET_ARMS["time_gru"]
    runs = []
    for seed in args.seeds:
        r, state = train_seed(seed, train, val, args)
        r = {k.replace("thin ", "ours ").replace("thinned", f"thinned to {VAL_KEEP:.0%}"): v for k, v in r.items()}
        m, s0 = build(2), build(2)
        m.load_state_dict(state)
        s0.load_state_dict(torch.load(args.start / f"seed_{seed}.pt", map_location="cpu"))
        r["ours footage"] = ours_report(m, test, train_bg, train_bg_min)
        r["start footage"] = ours_report(s0, test, train_bg, train_bg_min)
        print(f"seed {seed}: held-out AUC " + ", ".join(
            f"{k} {r['start footage'][k]['auc']:.3f} -> {r['ours footage'][k]['auc']:.3f}" for k in test), flush=True)
        runs.append(r)
        torch.save(state, args.out / f"seed_{seed}.pt")
        (args.out / f"seed_{seed}.json").write_text(json.dumps({
            "arm": "time_gru", "feature_set": "time", "learning_rate": args.lr, "seed": seed, "count_mean": COUNT_STATS[0],
            "count_std": COUNT_STATS[1], "threshold": r["threshold"],
            "threshold_ours_1_per_min": r["ours footage"]["threshold_1_per_min_training_background"]}, indent=2) + "\n")
    summary = {}
    for k in test:
        for metric in ("auc", "caught", "alarms_per_min_background"):
            a = np.array([r["ours footage"][k][metric] for r in runs])
            b = np.array([r["start footage"][k][metric] for r in runs])
            summary[f"{k} {metric}"] = {"start": round(float(b.mean()), 4), "ours": round(float(a.mean()), 4),
                                        "diff": round(float((a - b).mean()), 4),
                                        "diff_std": round(float((a - b).std(ddof=1)), 4) if len(a) > 1 else None,
                                        "ours_higher": int((a > b).sum())}
    for cond in ("recorded", f"thinned to {VAL_KEEP:.0%}"):
        a = np.array([r[f"ours {cond}"]["auc"] for r in runs])
        b = np.array([r[f"start {cond}"]["auc"] for r in runs])
        summary[f"FRED validation {cond} auc"] = {"start": round(float(b.mean()), 4), "ours": round(float(a.mean()), 4),
                                                   "diff": round(float((a - b).mean()), 4)}
    report = {"arm": "time_gru, FRED + our flight 1", "start": str(args.start), "epochs": args.epochs, "lr": args.lr,
              "our_share": OUR_SHARE, "repeats": reps, "fa_per_min": FA_PER_MIN,
              "windows": {k: {"drone": int(v[2].sum()), "background": int((~v[2]).sum())} for k, v in ours.items()},
              "background_minutes": {"train": round(train_bg_min, 2),
                                     **{k: round(test[k][2], 2) for k in test}},
              "runs": runs, "summary": summary}
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


def _check():
    """The split puts each window where the header says, and nothing held out reaches training."""
    lb = [100, 100, 120, 120]
    row = lambda rec, s, cat, box: {"rec": rec, "w0": int(s * 1e6), "cat": cat, "box": box, "label_box": lb if cat == "drone" else None}
    rows = [row(RUN4, 100, "drone", lb), row(RUN4, 200, "drone", None), row(RUN4, 740, "drone", lb),
            row(RUN4, 740, "drone", [400, 400, 420, 420]), row(RUN4, 10, "background", lb), row(RUN4, 500, "background", lb),
            row(RUN2, 50, "background", lb), row(RUN2, 60, "background", None), row(RUN3, 10, "background", lb),
            row(RUN3, 300, "drone", lb), row(RUN3, 300, "unseen", lb)]
    w = our_windows(rows)
    assert [(r, s / 1e6, l) for r, s, _, l in w["train"]] == [(RUN4, 100, 1), (RUN4, 200, 1), (RUN4, 10, 0), (RUN2, 50, 0)]
    assert w["train"][1][2] == lb                                  # no CNN box: the label box
    assert [(s / 1e6, l) for _, s, _, l in w["test_dec5"]] == [(740, 1), (500, 0)]
    assert [(s / 1e6, l) for _, s, _, l in w["test_dec4"]] == [(10, 0), (300, 1)]
    print("ok: flight 1 and the backgrounds before it train; flight 2, the gap between flights and December 4 are held out")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--converted", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--start", type=Path, default=START)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--sequences", type=int, help="smoke test: only the first N FRED recordings")
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.converted is None or args.out is None:
        ap.error("--converted and --out are required")
    run(args)


if __name__ == "__main__":
    main()
