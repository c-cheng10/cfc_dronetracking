"""Reference statistics and short raw clips from our SilkyEvCam recordings of December 1, 2026, so other event datasets
can be converted to look like this camera (docs/HANDOFF_silkyev_dataset_2026-12-01.md).

python -m src.silkyev_reference            # needs runs/live/<stamp>.raw (Max's laptop only) and OpenEB

Writes experiments/silkyev/reference.json and experiments/silkyev/clips/<name>.npz. A clip holds x, y (uint16),
p (uint8, 1 = ON), t (int64 us from the clip start) and the live CSV windows inside it (columns as in runs/live/*.csv,
times shifted to the clip). numpy alone reads them: d = np.load(path); d["x"], ...

What is measured, per drone flight and pooled:
- sensor event rate per second (percentiles)
- background: events per pixel per second in windows where the CNN boxed nothing, and the share of the busiest 0.1% of
  pixels (hot pixels)
- ON share of all events
- drone boxes: the live CNN box in windows where the GRU fired (almost all on the drone in these runs): side, events
  inside per 0.5 s, and events per box pixel per 0.5 s, by box side
- prop signal: 32x32 px cells whose event count, in 0.25 ms bins over a 0.5 s window, has an FFT peak in 200-450 Hz at
  least 8x the 60-1500 Hz median (a blade-pass peak): frequency, peak-to-median ratio, events in the cell
"""

import csv
import json
from pathlib import Path

import numpy as np

OUT = Path("experiments/silkyev")
LIVE = Path("runs/live")
W, H = 640, 480
CELL, BIN_US, WIN_US = 32, 250, 500_000
NOISE = "20261201-112254"                       # still room, no drone, 20 s
FLIGHTS = {
    "20261201-143621": "drone flights, --denoise display, 173 s",
    "20261201-144042": "drone flights, --denoise off, 116 s",
    "20261201-144948": "--denoise off, 142 s; no prop signal found and 1 alarm (what the drone did is not recorded)",
    "20261201-151823": "drone at about 10 m, in frame about 90% of the run (Max), 140 s",
    "20261201-153055": "--denoise off, no calibration, 231 s; all confirmations at 194-210 s (drone close)",
}


def load_raw(path):
    """Events of a camera .raw in time order, as the live demo reads them (out-of-order stamps sorted and lifted)."""
    from metavision_core.event_io import EventsIterator
    xs, ys, ps, ts, last = [], [], [], [], -1
    for ev in EventsIterator(str(path), delta_t=100_000):
        if len(ev):
            t = ev["t"].astype(np.int64)
            o = np.argsort(t, kind="stable")
            t = np.maximum(t[o], last)
            last = int(t[-1])
            xs.append(ev["x"][o].astype(np.uint16)); ys.append(ev["y"][o].astype(np.uint16))
            ps.append(ev["p"][o].astype(np.uint8)); ts.append(t)
    return tuple(np.concatenate(v) for v in (xs, ys, ps, ts))


def read_csv(stamp):
    rows = list(csv.DictReader(open(LIVE / f"{stamp}.csv")))
    for r in rows:
        r["w0"] = int(r["window_start_us"])
        r["box"] = None if r["x1"] == "" else [float(r[k]) for k in ("x1", "y1", "x2", "y2")]
    return rows


def pct(v, q=(10, 50, 90)):
    v = np.asarray(v, float)
    return {f"p{k}": round(float(np.percentile(v, k)), 4) for k in q} if len(v) else None


def prop_cells(x, y, t, starts, width=W, height=H):
    """Blade-pass peaks per 0.5 s window starting at each of starts: one dict per (window, cell) with a peak."""
    nx, nb = -(-width // CELL), WIN_US // BIN_US
    cell = (y // CELL).astype(np.int32) * nx + (x // CELL).astype(np.int32)
    f = np.fft.rfftfreq(nb, BIN_US / 1e6)
    band = (f >= 60) & (f <= 1500)
    found = []
    for w0 in starts:
        a, b = np.searchsorted(t, [w0, w0 + WIN_US])
        c = np.bincount(cell[a:b] * nb + (t[a:b] - w0) // BIN_US, minlength=nx * -(-height // CELL) * nb)
        c = c.reshape(-1, nb).astype(np.float32)
        tot = c.sum(1)
        sel = np.flatnonzero(tot >= 100)
        if not len(sel):
            continue
        s = np.abs(np.fft.rfft(c[sel] - c[sel].mean(1, keepdims=True), axis=1))[:, band]
        ratio, hz = s.max(1) / np.median(s, 1), f[band][s.argmax(1)]
        for i in np.flatnonzero((ratio >= 8) & (hz >= 200) & (hz <= 450) & (np.abs(hz - 120 * np.round(hz / 120)) > 4)):
            found.append({"w0": int(w0), "x": int(sel[i] % nx * CELL), "y": int(sel[i] // nx * CELL),
                          "events": int(tot[sel[i]]), "hz": float(hz[i]), "ratio": float(ratio[i])})
    return found


def flight_stats(stamp):
    x, y, p, t = load_raw(LIVE / f"{stamp}.raw")
    rows = read_csv(stamp)
    per_s = np.bincount((t - t[0]) // 1_000_000)
    quiet = [r for r in rows if r["box"] is None]
    pix = np.zeros(W * H, np.int64)
    secs = 0.0
    for r in quiet[::2]:                                        # non-overlapping
        a, b = np.searchsorted(t, [r["w0"], r["w0"] + WIN_US])
        pix += np.bincount(y[a:b].astype(np.int64) * W + x[a:b], minlength=W * H)
        secs += WIN_US / 1e6
    top = np.sort(pix)[::-1]
    boxes = []
    for r in rows:
        if int(r["alarm"]) and r["box"]:
            x1, y1, x2, y2 = r["box"]
            side = max(x2 - x1, y2 - y1)
            area = max((x2 - x1) * (y2 - y1), 1.0)
            boxes.append((side, int(r["n_events"]), int(r["n_events"]) / area))
    boxes = np.array(boxes).reshape(-1, 3)
    by_side = {}
    for lo, hi in ((0, 16), (16, 32), (32, 64), (64, 10_000)):
        m = (boxes[:, 0] >= lo) & (boxes[:, 0] < hi)
        if m.any():
            by_side[f"{lo}-{hi if hi < 10_000 else 'up'} px"] = {
                "windows": int(m.sum()), "events_in_box": pct(boxes[m, 1]), "events_per_box_px": pct(boxes[m, 2])}
    starts = sorted(r["w0"] for r in rows)[::2]
    cells = prop_cells(x, y, t, starts)
    stats = {
        "note": FLIGHTS.get(stamp, ""), "events": int(len(t)), "seconds": round((int(t[-1]) - int(t[0])) / 1e6, 1),
        "events_per_s": pct(per_s, (10, 50, 90, 99)), "on_share": round(float(p.mean()), 4),
        "background_events_per_px_per_s": round(float(pix.sum() / (W * H) / secs), 4) if secs else None,
        "busiest_0.1pct_pixels_share": round(float(top[:W * H // 1000].sum() / max(top.sum(), 1)), 4),
        "alarm_boxes": {"windows": int(len(boxes)), "side_px": pct(boxes[:, 0]) if len(boxes) else None, "by_side": by_side},
        "prop_cells": {"cell_windows": len(cells), "seconds": len({c["w0"] // 1_000_000 for c in cells}),
                       "hz": pct([c["hz"] for c in cells]), "ratio": pct([c["ratio"] for c in cells]),
                       "events_per_cell": pct([c["events"] for c in cells])},
    }
    return stats, (x, y, p, t), rows, cells


def save_clip(name, ev, rows, t0, seconds, why):
    x, y, p, t = ev
    a, b = np.searchsorted(t, [t0, t0 + int(seconds * 1e6)])
    inside = [r for r in rows if t0 <= r["w0"] < t0 + seconds * 1e6]
    cols = ["window_start_us", "x1", "y1", "x2", "y2", "n_events", "score", "alarm", "voted"]
    table = np.array([[r["w0"] - t0] + [float(r[c]) if r[c] not in ("", "nan") else np.nan for c in cols[1:]]
                      for r in inside], float).reshape(-1, len(cols))
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "clips" / f"{name}.npz", x=x[a:b], y=y[a:b], p=p[a:b], t=t[a:b] - t0,
                        windows=table, window_columns=np.array(cols))
    return {"file": f"clips/{name}.npz", "events": int(b - a), "seconds": seconds, "source_t0_us": int(t0), "why": why}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref, clips = {"flights": {}}, {}
    for stamp in FLIGHTS:
        print("measuring", stamp, flush=True)
        stats, ev, rows, cells = flight_stats(stamp)
        ref["flights"][stamp] = stats
        t_first = int(ev[3][0])
        if stamp == "20261201-151823":                          # far drone: weakest prop peak, and smallest box the CNN found on one
            no_box = [c for c in cells if not any(r["box"] and r["w0"] == c["w0"] for r in rows) and c["events"] >= 300]
            weak = min(no_box or cells, key=lambda c: c["events"])
            clips["far_weak"] = save_clip("far_weak_151823", ev, rows, weak["w0"] - 500_000, 2.0,
                                          f"10 m flight: weakest prop peak ({weak['events']} events in a 32 px cell, "
                                          f"{weak['hz']:.0f} Hz) at cell ({weak['x']}, {weak['y']}), no CNN box")
            boxed = [(c, r) for c in cells for r in rows if r["box"] and r["w0"] == c["w0"]
                     and c["x"] < r["box"][2] and c["x"] + CELL > r["box"][0] and c["y"] < r["box"][3] and c["y"] + CELL > r["box"][1]
                     and r["box"][0] > 0 and r["box"][1] > 0 and r["box"][2] < W and r["box"][3] < H]   # not cut by the frame edge
            if boxed:
                c, r = min(boxed, key=lambda cr: (cr[1]["box"][2] - cr[1]["box"][0]) * (cr[1]["box"][3] - cr[1]["box"][1]))
                clips["far_boxed"] = save_clip("far_boxed_151823", ev, rows, c["w0"] - 500_000, 2.0,
                                               f"10 m flight: prop peak inside the CNN's smallest box on one "
                                               f"({r['x1']},{r['y1']})-({r['x2']},{r['y2']}), GRU score {r['score']}")
            clips["background"] = save_clip("background_151823", ev, rows, t_first, 2.0,
                                            "first 2 s of the 10 m run, before the drone was boxed (outdoor background)")
        if stamp == "20261201-153055":                          # close drone, confirmed
            voted = [r for r in rows if int(r["voted"])]
            if voted:
                clips["close_confirmed"] = save_clip("close_confirmed_153055", ev, rows, voted[0]["w0"] - 500_000, 2.0,
                                                     "first confirmed window of the raw-view run (drone a few metres away)")
        if stamp == "20261201-144042":
            alarm = [r for r in rows if int(r["alarm"]) and r["box"]]
            if alarm:
                r = sorted(alarm, key=lambda r: int(r["n_events"]))[len(alarm) // 2]
                clips["mid_alarm"] = save_clip("mid_alarm_144042", ev, rows, r["w0"] - 500_000, 2.0,
                                               f"median alarm window by events in box ({r['n_events']}), --denoise off run")
        del ev
    x, y, p, t = load_raw(LIVE / f"{NOISE}.raw")
    ref["still_room_noise"] = {"recording": NOISE, "note": "indoors, still scene, no drone, room lights not flickering",
                               "events_per_px_per_s": round(len(t) / (W * H) / ((int(t[-1]) - int(t[0])) / 1e6), 4),
                               "on_share": round(float(p.mean()), 4)}
    clips["still_room"] = save_clip("still_room_112254", (x, y, p, t), [], int(t[0]), 10.0,
                                    "10 s of a still room, no drone (sensor noise only)")
    ref["clips"] = clips
    (OUT / "reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    print(json.dumps({k: v for k, v in ref.items() if k != "flights"}, indent=1))
    for stamp, s in ref["flights"].items():
        print(stamp, {k: s[k] for k in ("events_per_s", "background_events_per_px_per_s", "on_share")},
              s["alarm_boxes"]["by_side"].keys(), s["prop_cells"]["seconds"])


if __name__ == "__main__":
    main()
