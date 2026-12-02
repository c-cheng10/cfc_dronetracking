"""Convert FRED (and, with an adapter, other event datasets) to look like our camera: SilkyEvCam Gen3.1, 640x480,
15 um pixels, Computar M0814-MP2 8 mm lens, 1.875 mrad per pixel. Handoff: docs/HANDOFF_silkyev_dataset_2026-12-01.md.

python -m src.data.silky_convert --check                                   # self-test, no data needed
python -m src.data.silky_convert --calibrate train/91 train/218 train/32   # converted stats vs our camera, per threshold
python -m src.data.silky_convert --threshold 4 --sequences phase3-train    # -> data/FRED_silky/t4/<split>/<num>/<num>/

Geometry. FRED was recorded with a Prophesee EVK4 HD (Sony IMX636, 1280x720, 4.86 um pixels) behind an 8 mm optic
(FRED paper, arXiv 2506.05163). That is our focal length, so only the pitch differs: 15 / 4.86 = 3.09. FACTOR = 3,
2.8% short of exact, because a non-integer factor makes blocks of uneven size. 3x3 FRED pixels cover 213 um^2, one of
ours 225. The output is 426x240 (FRED's last 2 columns are dropped so every block is whole) at our angular resolution;
its field of view, 42.5 x 24.7 degrees, is a crop of our 62 x 48.

Events. Summing a block's events would overcount: each small pixel fires on its own contrast crossings, so an edge
gives up to 9x the events one large pixel would, and a feature thinner than the block (a far drone's blades) more.
Each block therefore integrates and fires, per polarity: it counts incoming events, emits one when the count reaches
--threshold, and forgets its count when no event of that polarity has reached it for --leak-us. --threshold 1 is plain
binning. Pick the threshold with --calibrate, which prints, per threshold, the statistics measured on our camera in
experiments/silkyev/reference.json. Our camera's sensor noise is not added; see the handoff.

Output mirrors FRED's layout, so loaders for data/FRED work with the root changed:
  <out>/<split>/<num>/<num>/Event/events.npy   dtype of src/data/ecf_convert.py (x, y uint16; p uint8; t uint32 us)
  <out>/<split>/<num>/<num>/coordinates.txt    FRED's lines with the box corners divided by FACTOR
  <out>/<split>/<num>/<num>/silky.json         factor, threshold, leak, events in and out
FRED's challenging (test) split stays closed: there is no option for it.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from src import phase1_find as finder
from src.data.cnn_windows import load_splits
from src.data.ecf_convert import OUT_DTYPE

FACTOR = 3
FRED_W, FRED_H = 1280, 720
OUT_W, OUT_H = FRED_W // FACTOR, FRED_H // FACTOR          # 426 x 240
LEAK_US = 5_000
REFERENCE = Path("experiments/silkyev/reference.json")
CALIBRATE_THRESHOLDS = (1, 2, 3, 4, 6, 9)


@njit(cache=True)
def _fire(x, y, p, t, factor, threshold, leak_us, out_w, out_h):
    """Indices of the input events at which a block fires (see the module docstring)."""
    count = np.zeros(2 * out_h * out_w, np.int32)
    last = np.full(2 * out_h * out_w, -(1 << 62), np.int64)
    fired = np.empty(len(x), np.int64)
    k = 0
    for i in range(len(x)):
        bx, by = x[i] // factor, y[i] // factor
        if bx >= out_w or by >= out_h:
            continue
        j = (min(p[i], 1) * out_h + by) * out_w + bx
        if t[i] - last[j] > leak_us:
            count[j] = 0
        last[j] = t[i]
        count[j] += 1
        if count[j] >= threshold:
            count[j] = 0
            fired[k] = i
            k += 1
    return fired[:k]


def integrate_fire(x, y, p, t, threshold, leak_us=LEAK_US, factor=FACTOR, out_w=OUT_W, out_h=OUT_H):
    """Events of the large-pixel camera: (x, y, p, t) at 1/factor resolution."""
    i = _fire(np.asarray(x, np.int32), np.asarray(y, np.int32), np.asarray(p, np.int32), np.asarray(t, np.int64),
              factor, threshold, leak_us, out_w, out_h)
    return (np.asarray(x)[i] // factor, np.asarray(y)[i] // factor, np.asarray(p)[i], np.asarray(t)[i])


def read_coordinates(path):
    """coordinates.txt -> list of (time string, [x1, y1, x2, y2], id string, class string)."""
    rows = []
    for line in open(path):
        if not line.strip():
            continue
        t_str, rest = line.split(":", 1)
        f = [s.strip() for s in rest.split(",")]
        rows.append((t_str.strip(), [float(v) for v in f[:4]], f[4], ",".join(f[5:])))
    return rows


def load_tracks(seq_root):
    """Like phase1_find.load_tracks for any root holding a coordinates.txt, without clipping."""
    tracks = {}
    for t_str, box, i, cls in read_coordinates(Path(seq_root) / "coordinates.txt"):
        tr = tracks.setdefault(int(float(i)), {"t": [], "box": [], "cls": cls})
        tr["t"].append(round(float(t_str) * 1e6)); tr["box"].append(box)
    for tr in tracks.values():
        o = np.argsort(tr["t"])
        tr["t"], tr["box"] = np.asarray(tr["t"], np.int64)[o], np.asarray(tr["box"], float)[o]
    return tracks


def sequence_root(root, name):
    split, num = name.split("/")
    return Path(root) / split / num / num


def convert_sequence(name, out_root, threshold, leak_us=LEAK_US, src_root=finder.DATA):
    src, dst = sequence_root(src_root, name), sequence_root(out_root, name)
    ev = np.load(src / "Event/events.npy", mmap_mode="r")
    x, y, p, t = integrate_fire(ev["x"], ev["y"], ev["p"], ev["t"], threshold, leak_us)
    (dst / "Event").mkdir(parents=True, exist_ok=True)
    out = np.empty(len(t), OUT_DTYPE)
    out["x"], out["y"], out["p"], out["t"] = x, y, p, t
    np.save(dst / "Event/events.npy", out)
    with open(dst / "coordinates.txt", "w") as f:
        for t_str, box, i, cls in read_coordinates(src / "coordinates.txt"):
            f.write(f"{t_str}: " + ", ".join(f"{v / FACTOR:.3f}" for v in box) + f", {i}, {cls}\n")
    meta = {"source": name, "factor": FACTOR, "threshold": threshold, "leak_us": leak_us, "width": OUT_W,
            "height": OUT_H, "events_in": int(len(ev)), "events_out": int(len(out))}
    (dst / "silky.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def sequences(names):
    out = []
    for n in names:
        out += load_splits("phase3")[0] if n == "phase3-train" else load_splits("phase3")[1] if n == "phase3-val" else [n]
    return out


def calibrate(names, leak_us=LEAK_US):
    """Per threshold: the statistics of experiments/silkyev/reference.json, measured on converted FRED, beside ours."""
    from src.silkyev_reference import prop_cells
    ref = json.loads(REFERENCE.read_text())["flights"]
    bins = ((0, 16), (16, 32), (32, 64), (64, 10_000))
    label = lambda lo, hi: f"{lo}-{hi if hi < 10_000 else 'up'} px"
    ours = {label(*b): [f["alarm_boxes"]["by_side"][label(*b)]["events_per_box_px"]["p50"]
                        for f in ref.values() if label(*b) in f["alarm_boxes"]["by_side"]] for b in bins}
    print("ours (median over flights of the median events per box pixel per 0.5 s, CNN alarm boxes):")
    print("  " + "  ".join(f"{k}: {np.median(v):.2f}" if v else f"{k}: -" for k, v in ours.items()))
    print(f"  background events/px/s: {np.median([f['background_events_per_px_per_s'] for f in ref.values()]):.4f}; "
          f"blade-pass peak ratio p50: {np.median([f['prop_cells']['ratio']['p50'] for f in ref.values() if f['prop_cells']['ratio']]):.1f}")
    for thr in CALIBRATE_THRESHOLDS:
        dens, bg_events, bg_px_s, ratios, on = {label(*b): [] for b in bins}, 0, 0.0, [], []
        for name in names:
            src = sequence_root(finder.DATA, name)
            ev = np.load(src / "Event/events.npy", mmap_mode="r")
            x, y, p, t = integrate_fire(ev["x"], ev["y"], ev["p"], ev["t"], thr, leak_us)
            x, y, t = x.astype(np.int32), y.astype(np.int32), t.astype(np.int64)
            on.append(float(p.mean()))
            tracks = {i: {**tr, "box": tr["box"] / FACTOR} for i, tr in load_tracks(src).items()}
            starts = np.arange(0, int(t[-1]) - finder.WIN_US + 1, 2 * finder.HOP_US)
            for w0 in starts:
                a, b = np.searchsorted(t, [w0, w0 + finder.WIN_US])
                gts = finder.gt_in_window(tracks, w0, w0 + finder.WIN_US)
                inside = np.zeros(b - a, bool)
                for _, _, g, nf in gts:
                    m = (x[a:b] >= g[0]) & (x[a:b] < g[2]) & (y[a:b] >= g[1]) & (y[a:b] < g[3])
                    inside |= m
                    if nf >= finder.MIN_GT_FRAMES:
                        side, area = max(g[2] - g[0], g[3] - g[1]), max((g[2] - g[0]) * (g[3] - g[1]), 1.0)
                        dens[next(label(*bb) for bb in bins if bb[0] <= side < bb[1])].append(m.sum() / area)
                bg_events += int((~inside).sum())
                bg_px_s += OUT_W * OUT_H * finder.WIN_US / 1e6
            ratios += [c["ratio"] for c in prop_cells(x, y, t, starts, OUT_W, OUT_H)]
        print(f"threshold {thr}: " + "  ".join(f"{k}: {np.median(v):.2f}" if v else f"{k}: -" for k, v in dens.items())
              + f" | background {bg_events / bg_px_s:.4f} | peak ratio p50 {np.median(ratios) if ratios else float('nan'):.1f}"
              f" ({len(ratios)} cells) | ON share {np.mean(on):.3f}")


def _check():
    import tempfile
    rng = np.random.default_rng(0)
    n = 20000
    x, y = rng.integers(0, FRED_W, n), rng.integers(0, FRED_H, n)
    p, t = rng.integers(0, 2, n), np.sort(rng.integers(0, 2_000_000, n))
    x[:5000], y[:5000] = rng.integers(600, 609, 5000), rng.integers(300, 306, 5000)    # a busy 9x6 patch
    for thr, leak in ((1, LEAK_US), (3, LEAK_US), (4, 200)):
        count, last, want = {}, {}, []
        for i in range(n):                                          # the rule, written out plainly
            bx, by = x[i] // FACTOR, y[i] // FACTOR
            if bx >= OUT_W or by >= OUT_H:
                continue
            j = (p[i], bx, by)
            if t[i] - last.get(j, -(1 << 62)) > leak:
                count[j] = 0
            last[j] = t[i]
            count[j] = count.get(j, 0) + 1
            if count[j] >= thr:
                count[j] = 0
                want.append(i)
        got = _fire(x.astype(np.int32), y.astype(np.int32), p.astype(np.int32), t.astype(np.int64), FACTOR, thr, leak, OUT_W, OUT_H)
        assert np.array_equal(got, want), f"kernel differs from the plain rule at threshold {thr}"
    cx, cy, _, _ = integrate_fire(x, y, p, t, 1)
    assert len(cx) == int(((x < OUT_W * FACTOR) & (y < OUT_H * FACTOR)).sum()) and cx.max() < OUT_W and cy.max() < OUT_H
    with tempfile.TemporaryDirectory() as tmp:                      # a fake FRED recording through the file format
        src = sequence_root(tmp + "/src", "train/1")
        (src / "Event").mkdir(parents=True)
        ev = np.empty(n, OUT_DTYPE)
        ev["x"], ev["y"], ev["p"], ev["t"] = x, y, p, t
        np.save(src / "Event/events.npy", ev)
        (src / "coordinates.txt").write_text("0.5: 600.0, 300.0, 630.0, 330.0, 1, DJI Mini 2\n0.533333: 603, 303, 633, 333, 1, DJI Mini 2\n")
        meta = convert_sequence("train/1", tmp + "/out", 3, src_root=tmp + "/src")
        dst = sequence_root(tmp + "/out", "train/1")
        back = np.load(dst / "Event/events.npy")
        assert back.dtype == OUT_DTYPE and len(back) == meta["events_out"] < n
        tr = load_tracks(dst)[1]
        assert tr["cls"] == "DJI Mini 2" and np.allclose(tr["box"][0], [200, 100, 210, 110]) and tr["t"][1] == 533333
    print(f"ok: kernel equals the plain rule at 3 settings; threshold 1 is binning; file round trip "
          f"({meta['events_in']} -> {meta['events_out']} events at threshold 3)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--calibrate", nargs="+", metavar="SEQ", help="sequences to measure at thresholds 1-9")
    ap.add_argument("--sequences", nargs="+", default=["phase3-train"], help="names, phase3-train or phase3-val")
    ap.add_argument("--threshold", type=int, help="events per block per polarity for one output event")
    ap.add_argument("--leak-us", type=int, default=LEAK_US)
    ap.add_argument("--out", type=Path, help="default data/FRED_silky/t<threshold>")
    args = ap.parse_args()
    if args.check:
        return _check()
    if args.calibrate:
        return calibrate(sequences(args.calibrate), args.leak_us)
    if args.threshold is None:
        ap.error("--threshold is required (pick it with --calibrate)")
    out = args.out or Path(f"data/FRED_silky/t{args.threshold}")
    for name in sequences(args.sequences):
        m = convert_sequence(name, out, args.threshold, args.leak_us)
        print(f"{name}: {m['events_in'] / 1e6:.1f} M -> {m['events_out'] / 1e6:.1f} M events -> {sequence_root(out, name)}")


if __name__ == "__main__":
    main()
