"""E19: fine-tune time_gru with the blade-pass frequency as an auxiliary target (docs/PLAN_overnight_2026-12-03.md).

python -m src.train.blade_aux_gru --check                 # synthetic, no data
python -m src.train.blade_aux_gru thin-val                # validation packets thinned to 15% (CPU, cached once)
python -m src.train.blade_aux_gru train --out DIR         # control and aux, seeds 0-4 alternating, until --stop-new

Labels are free: every Phase 3 window row holds the Phase 1 FFT's peak_hz and prominence (score). The auxiliary target
(z-scored log peak_hz) is used only on drone windows with 150 <= peak_hz <= 1000 and score >= the median score of those
training windows. Everything else is identical between the arms; the aux head is a linear layer on the readout's pooled
mean and peak states. seed_N.pt holds only the PacketGRU weights, so it loads wherever time_gru does.
"""

import argparse
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import phase1_fft as phase1
from src.data import event_packets
from src.data.cnn_windows import load_splits
from src.data.event_packets import load_packets
from src.models.packet_models import PacketGRU
from src.phase1_multiseq import metrics, tune_threshold
from src.train.packets import tensors, write_bundle

START = Path("runs/phase3-2026-11-24/lr0.01/time_gru")
OUT = Path("runs/overnight-2026-12-03")
EPOCHS, LR, BATCH, CLIP, AUX_WEIGHT = 10, 0.001, 128, 1.0, 0.5
BAND = (150.0, 1000.0)
COUNT_STATS = (7.447931289672852, 2.3163297176361084)
SEEDS = (0, 1, 2, 3, 4)
KEEP = 0.15
THIN = OUT / "val_thin15.pkl"


class AuxGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = PacketGRU(2, 38)
        self.head = nn.Linear(76, 1)

    def forward(self, features, mask, count):
        states, _ = self.base.gru(features)
        keep = mask.unsqueeze(-1)
        mean = (states * keep).sum(1) / keep.sum(1)
        peak = states.masked_fill(~keep, -torch.inf).amax(1)
        pooled = torch.cat((mean, peak), 1)
        logit = self.base.readout.linear(torch.cat((pooled, count.unsqueeze(1)), 1)).squeeze(1)
        return logit, self.head(pooled).squeeze(1)


def aux_labels(rows, cut=None):
    """(mask, log Hz, cut): drone windows in the band whose FFT prominence is at least cut (default: their median)."""
    hz = np.array([float(r["peak_hz"]) for r in rows])
    prom = np.array([float(r["score"]) for r in rows])
    drone = np.array([int(r["label"]) for r in rows], bool)
    band = drone & (hz >= BAND[0]) & (hz <= BAND[1])
    if cut is None:
        cut = float(np.median(prom[band]))
    return band & (prom >= cut), np.log(np.clip(hz, 1, None)), cut


def to_device(store, device):
    return store                                      # stays in CPU memory; gpu_batch moves each batch (8 GB GPU)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def gpu_batch(store, index):
    gap, data, length, count = store
    index = index.cpu()
    longest = int(length[index].max())
    mask = torch.arange(longest)[None] < length[index][:, None]
    return data[index, :longest].to(DEVICE), mask.to(DEVICE), count[index].to(DEVICE)


@torch.no_grad()
def predict(model, store):
    model.eval()
    order = torch.argsort(store[2])
    logit, aux = torch.empty(len(order)), torch.empty(len(order))
    for index in order.split(256):
        a, b = model(*gpu_batch(store, index))
        logit[index], aux[index] = a.float().cpu(), b.float().cpu()
    return logit.numpy(), aux.numpy()


def thin_val():
    """Every validation window's events kept at 15% (fixed RNG per recording), re-packetised."""
    _, val_seq = load_splits("phase3")
    packets, counts = [], []
    for s in val_seq:
        split, num = s.split("/")
        rng = np.random.default_rng([15, int(num)])
        seen = []

        def fn(t, p, x, y):
            k = rng.random(len(t)) < KEEP
            seen.append(int(k.sum()))
            return t[k], p[k], x[k], y[k]

        out, rows = event_packets.build_sequence(s, {"k": fn})
        packets += [q[:, :2].copy() for q in out["k"]]
        counts += seen
        print(f"{datetime.now():%H:%M:%S} thin {s}: {len(rows)} windows", flush=True)
    THIN.parent.mkdir(parents=True, exist_ok=True)
    tmp = THIN.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps((packets, np.log1p(np.array(counts, np.float32)))))
    tmp.replace(THIN)


def train_one(arm, seed, data, device):
    train_store, train_y, mask, target = data["train"]
    torch.manual_seed(seed)
    model = AuxGRU().to(device)
    model.base.load_state_dict(torch.load(START / f"seed_{seed}.pt", map_location=device))
    y = torch.from_numpy(train_y.astype(np.float32)).to(device)
    m = torch.from_numpy(mask).to(device)
    z = torch.from_numpy(target.astype(np.float32)).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=(len(y) - y.sum()) / y.sum())
    weight = AUX_WEIGHT if arm == "aux" else 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    losses, t0 = [], time.time()
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for index in torch.randperm(len(y)).split(BATCH):
            opt.zero_grad(set_to_none=True)
            logit, aux = model(*gpu_batch(train_store, index))
            i = index.to(device)
            loss = bce(logit, y[i])
            sel = m[i]
            if weight and sel.any():
                loss = loss + weight * ((aux[sel] - z[i][sel]) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            total += loss.item() * len(index)
        losses.append(total / len(y))
        if not np.isfinite(losses[-1]):
            raise FloatingPointError(f"{arm} seed {seed}: non-finite loss")
        print(f"{datetime.now():%H:%M:%S} {arm} seed {seed} epoch {epoch + 1}/{EPOCHS}: loss {losses[-1]:.4f} "
              f"({(time.time() - t0) / (epoch + 1):.0f} s/epoch)", flush=True)
    return model, losses


def evaluate(model, seed, data, device):
    from src import finder_fusion as ff
    train_store, train_y, _, _ = data["train"]
    val_store, val_y, val_mask, val_logz = data["val"]
    threshold = tune_threshold(predict(model, train_store)[0][~train_y])
    s, aux = predict(model, val_store)
    res = metrics(s[val_y], s[~val_y], threshold)
    res = {k: float(v) for k, v in res.items()}
    mu, sd = data["zstats"]
    err = np.abs(np.exp(aux[val_mask] * sd + mu) - np.exp(val_logz[val_mask]))
    res["aux_median_abs_err_hz"] = float(np.median(err))
    if data.get("thin") is not None:
        st, _ = predict(model, data["thin"])
        thin = metrics(st[val_y], st[~val_y], threshold)
        res.update({f"thin15_{k}": float(thin[k]) for k in ("auc", "recall", "fa_per_min")})
    # CNN pipeline, 1 box, 3-of-4 vote, this model's own threshold
    results, packets, counts, _ = ff.load_set("val", seed, boxes=1)
    st = tensors(packets, counts, "time", False, COUNT_STATS)
    sc, _ = predict(model, to_device(st, device))
    voted = ff.summarise(results, ff.split_like(results, sc), threshold, ff.any_vote)
    res.update({f"cnn1_{k}": float(v) for k, v in voted.items()})
    res["threshold"] = float(threshold)
    return res


def load_data(device):
    train_seq, val_seq = load_splits("phase3")
    tp, tc, ty, trows = load_packets(train_seq)
    vp, vc, vy, vrows = load_packets(val_seq)
    mask, logz, cut = aux_labels(trows)
    mu, sd = float(logz[mask].mean()), float(logz[mask].std())
    vmask, vlogz, _ = aux_labels(vrows, cut)
    data = {"train": (to_device(tensors(tp, tc, "time", False, COUNT_STATS), device), ty, mask, (logz - mu) / sd),
            "val": (to_device(tensors(vp, vc, "time", False, COUNT_STATS), device), vy, vmask, vlogz),
            "zstats": (mu, sd), "cut": cut, "n_aux_train": int(mask.sum()), "n_aux_val": int(vmask.sum()), "thin": None}
    return data


def train(out, stop_new):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(parents=True, exist_ok=True)
    data = load_data(device)
    print(f"{datetime.now():%H:%M:%S} data on {device}: aux windows train {data['n_aux_train']}, val {data['n_aux_val']}, "
          f"prominence cut {data['cut']:.2f}, log-Hz mean {data['zstats'][0]:.3f} std {data['zstats'][1]:.3f}", flush=True)
    log = out / "runs.jsonl"
    for seed in SEEDS:
        for arm in ("control", "aux"):
            if datetime.now() >= stop_new:
                print(f"{datetime.now():%H:%M:%S} stop time reached: not starting {arm} seed {seed}", flush=True)
                return
            if data["thin"] is None and THIN.is_file():
                p, c = pickle.loads(THIN.read_bytes())
                data["thin"] = to_device(tensors(p, c, "time", False, COUNT_STATS), device)
            model, losses = train_one(arm, seed, data, device)
            res = evaluate(model, seed, data, device)
            (out / arm).mkdir(exist_ok=True)
            torch.save(model.base.state_dict(), out / arm / f"seed_{seed}.pt")
            torch.save(model.head.state_dict(), out / arm / f"head_{seed}.pt")
            write_bundle(out / arm, {"seed": seed, "threshold": res["threshold"], "count_mean": COUNT_STATS[0],
                                     "count_std": COUNT_STATS[1]}, "time_gru", "time", LR)
            entry = {"arm": arm, "seed": seed, "losses": losses, **res,
                     "thin_available": data["thin"] is not None, "finished": f"{datetime.now():%H:%M:%S}"}
            with log.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            print(f"{datetime.now():%H:%M:%S} {arm} seed {seed}: AUC {res['auc']:.4f} thin15 "
                  f"{res.get('thin15_auc', float('nan')):.4f} cnn1 recall_v {res['cnn1_recall_voted']:.3f} "
                  f"fpm_v {res['cnn1_false_per_min_voted']:.2f} aux err {res['aux_median_abs_err_hz']:.0f} Hz", flush=True)


def thin_score(out):
    """Secondary (a) for every saved model, after the thinned set exists: the same thinned windows for both arms."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, val_seq = load_splits("phase3")
    _, _, vy, _ = load_packets(val_seq)
    p, c = pickle.loads(THIN.read_bytes())
    store = to_device(tensors(p, c, "time", False, COUNT_STATS), device)
    rows = []
    for arm in ("control", "aux"):
        for seed in SEEDS:
            f = out / arm / f"seed_{seed}.pt"
            if not f.is_file():
                continue
            model = AuxGRU().to(device)
            model.base.load_state_dict(torch.load(f, map_location=device))
            threshold = json.loads((out / arm / f"seed_{seed}.json").read_text())["threshold"]
            s, _ = predict(model, store)
            m = metrics(s[vy], s[~vy], threshold)
            rows.append({"arm": arm, "seed": seed, **{f"thin15_{k}": float(m[k]) for k in ("auc", "recall", "fa_per_min")}})
            print(json.dumps(rows[-1]), flush=True)
    (out / "thin15.json").write_text(json.dumps(rows, indent=2) + "\n")


def check():
    rows = [{"peak_hz": h, "score": s, "label": l} for h, s, l in
            [(300, 10, 1), (300, 2, 1), (100, 20, 1), (500, 30, 0), (900, 12, 1)]]
    mask, _, cut = aux_labels(rows)
    assert cut == 10.0 and mask.tolist() == [True, False, False, False, True], (cut, mask)
    model = AuxGRU()
    feats = torch.randn(3, 7, 2)
    mask = torch.arange(7)[None] < torch.tensor([7, 3, 1])[:, None]
    logit, aux = model(feats, mask, torch.zeros(3))
    ref = model.base(None, feats, mask, torch.zeros(3))
    assert torch.allclose(logit, ref, atol=1e-6), "aux model's logit must equal PacketGRU's"
    assert aux.shape == (3,)
    print("check ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("thin-val", "train", "thin-score"))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT / "e19")
    ap.add_argument("--stop-new", default="06:30", help="HH:MM: no new run starts after this")
    a = ap.parse_args()
    if a.check:
        return check()
    if a.cmd == "thin-val":
        return thin_val()
    if a.cmd == "thin-score":
        return thin_score(a.out)
    hh, mm = map(int, a.stop_new.split(":"))
    stop = datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0)
    if stop <= datetime.now():
        raise SystemExit("stop time already passed")
    train(a.out, stop)


if __name__ == "__main__":
    main()
