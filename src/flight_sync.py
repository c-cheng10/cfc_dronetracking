"""Line a DJI flight log up with a labelled event recording and attach the drone's flight data to every labelled frame.

python -m src.flight_sync --flight runs/flight/20261204-151930.csv --labels experiments/labels/20261204-151756_coordinates.txt \\
    --out experiments/labels/20261204-151756_flight.csv

The flight log: DJI Fly's FlightRecord (version 14, encrypted), decoded to CSV with dji-log
(github.com/lvauvillier/dji-log-parser, v0.8.0) and the user's DJI App Key; one row every 0.1 s. Not in git (runs/flight/).

Clock: the log's clock (DJI, from the phone) and the recording's (the laptop) differ, so the offset is measured, not
taken from the clocks. Labels give the drone's image speed (box centre motion in box sides per second, on a 0.5 s grid,
since keyframed boxes move linearly between keyframes); the log gives its flight speed. The offset is the one in
SEARCH_S (around the clocks' own offset) where the two agree best by rank correlation. The result is checked against
the takeoff: AutoTakeoff in the log should land just before the first label.

Per labelled frame (30 Hz) it writes the recording time, the box, the matching flight time, height above takeoff
(barometric), height from the downward sensors, velocity (x, y, z; m/s), yaw, flight state, and a position estimate:
metres east and north of the first GPS fix when the log has one (December 5), else x and y velocity integrated from
takeoff (December 4, under the overpass, never had a fix), which drifts as the flight goes on. Either way it is distance
from the takeoff point, which is the camera's position only if the drone took off beside it.
"""

import argparse
import csv
import datetime as dt
import json
from pathlib import Path

import numpy as np

SEARCH_S = 40.0
STEP_S = 0.1
EARTH_M = 6_371_000.0


def load_flight(path):
    rows = list(csv.DictReader(open(path)))
    num = lambda c: np.array([float(r[c]) if r[c] not in ("", None) else np.nan for r in rows])
    f = {k: num(c) for k, c in (("t", "CUSTOM.time"), ("height", "OSD.height"), ("vps_height", "OSD.vpsHeight"),
                                ("vx", "OSD.xSpeed"), ("vy", "OSD.ySpeed"), ("vz", "OSD.zSpeed"), ("yaw", "OSD.yaw"),
                                ("lat", "OSD.latitude"), ("lon", "OSD.longitude"))}
    f["state"] = np.array([r["OSD.flycState"] for r in rows])
    f["start"] = dt.datetime.fromisoformat(rows[0]["CUSTOM.dateTime"].replace("Z", "+00:00"))
    dtt = np.diff(f["t"], prepend=f["t"][0])
    fix = np.isfinite(f["lat"]) & (f["lat"] != 0) & np.isfinite(f["lon"]) & (f["lon"] != 0)
    if fix.mean() > 0.9:                       # GPS: metres east (x) and north (y) of the first fix
        lat0, lon0 = f["lat"][fix][0], f["lon"][fix][0]
        lat = np.where(fix, f["lat"], np.nan)
        lon = np.where(fix, f["lon"], np.nan)
        f["x"] = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * EARTH_M
        f["y"] = np.radians(lat - lat0) * EARTH_M
        f["position"] = "gps"
    else:                                      # no fix: velocity integrated from the start, which drifts
        f["x"], f["y"] = np.nancumsum(np.nan_to_num(f["vx"]) * dtt), np.nancumsum(np.nan_to_num(f["vy"]) * dtt)
        f["position"] = "velocity integrated"
    return f


def load_labels(path):
    rows = []
    for line in open(path):
        ts, rest = line.split(":", 1)
        rows.append([float(ts), *[float(s) for s in rest.split(",")[:4]]])
    return np.array(rows)


def rank_corr(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def find_offset(flight, labels, nominal):
    lt = labels[:, 0]
    cx, cy = (labels[:, 1] + labels[:, 3]) / 2, (labels[:, 2] + labels[:, 4]) / 2
    side = np.maximum(labels[:, 3] - labels[:, 1], labels[:, 4] - labels[:, 2])
    grid = np.arange(lt[0], lt[-1], 0.5)
    gx, gy, gs = (np.interp(grid, lt, v) for v in (cx, cy, side))
    img = np.hypot(np.diff(gx), np.diff(gy)) / 0.5 / np.maximum(gs[1:], 1)
    tm = (grid[1:] + grid[:-1]) / 2
    speed = np.sqrt(flight["vx"] ** 2 + flight["vy"] ** 2 + flight["vz"] ** 2)
    curve = []
    for off in np.arange(nominal - SEARCH_S, nominal + SEARCH_S + 1e-9, STEP_S):
        s = np.interp(tm - off, flight["t"], speed, left=np.nan, right=np.nan)
        m = ~np.isnan(s)
        if m.sum() >= 0.5 * len(tm):
            curve.append((round(float(off), 2), rank_corr(img[m], s[m])))
    best = max(curve, key=lambda c: c[1])
    return best, curve


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flight", type=Path, required=True, help="dji-log CSV")
    ap.add_argument("--labels", type=Path, required=True, help="<stamp>_coordinates.txt from the label tool's export")
    ap.add_argument("--first-event", help="the recording's first event as local clock time, default: its stamp",
                    default=None)
    ap.add_argument("--utc-offset-h", type=float, default=-5.0, help="local time minus UTC (EST: -5)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    flight, labels = load_flight(args.flight), load_labels(args.labels)
    stamp = args.labels.name.split("_")[0]                                  # 20261204-151756
    local = dt.datetime.strptime(args.first_event or stamp, "%Y%m%d-%H%M%S")
    first_utc = (local - dt.timedelta(hours=args.utc_offset_h)).replace(tzinfo=dt.timezone.utc)
    nominal = (flight["start"] - first_utc).total_seconds()
    (offset, corr), curve = find_offset(flight, labels, nominal)
    corrs = np.array([c for _, c in curve])
    takeoff = flight["t"][np.argmax(flight["state"] == "AutoTakeoff")] if (flight["state"] == "AutoTakeoff").any() else None

    ft = labels[:, 0] - offset
    inside = (ft >= flight["t"][0]) & (ft <= flight["t"][-1])
    cols = {k: np.interp(ft, flight["t"], flight[k], left=np.nan, right=np.nan)
            for k in ("height", "vps_height", "vx", "vy", "vz", "yaw", "x", "y")}
    idx = np.clip(np.searchsorted(flight["t"], ft), 0, len(flight["t"]) - 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "x1", "y1", "x2", "y2", "flight_t", "height_m", "vps_height_m", "vx", "vy", "vz", "yaw",
                    "state", "est_x_m", "est_y_m", "est_horizontal_from_takeoff_m"])
        for i in range(len(labels)):
            if not inside[i]:
                w.writerow([f"{labels[i, 0]:.6f}", *labels[i, 1:5], f"{ft[i]:.2f}"] + [""] * 10)
                continue
            w.writerow([f"{labels[i, 0]:.6f}", *labels[i, 1:5], f"{ft[i]:.2f}",
                        *(f"{cols[k][i]:.2f}" for k in ("height", "vps_height", "vx", "vy", "vz", "yaw")),
                        flight["state"][idx[i]], f"{cols['x'][i]:.2f}", f"{cols['y'][i]:.2f}",
                        f"{np.hypot(cols['x'][i], cols['y'][i]):.2f}"])
    side = np.maximum(labels[:, 3] - labels[:, 1], labels[:, 4] - labels[:, 2])
    dist = np.hypot(cols["x"], cols["y"])
    ok = inside & (dist > 1.0)
    summary = {"flight": str(args.flight), "labels": str(args.labels), "flight_start_utc": flight["start"].isoformat(),
               "offset_s": offset, "offset_from_clocks_s": round(nominal, 3), "clock_difference_s": round(nominal - offset, 2),
               "match_rank_corr": round(corr, 3), "match_rank_corr_median_over_search": round(float(np.median(corrs)), 3),
               "takeoff_flight_t": None if takeoff is None else float(takeoff),
               "takeoff_recording_t": None if takeoff is None else round(float(takeoff) + offset, 2),
               "first_label_t": float(labels[0, 0]), "labelled_frames": int(len(labels)),
               "frames_inside_flight": int(inside.sum()), "gps_fix_rows": int((flight["lat"] != 0).sum()), "position": flight["position"],
               "height_max_m": float(np.nanmax(flight["height"])),
               "est_horizontal_from_takeoff_m_p50_p90_max": [round(float(np.percentile(dist[inside], q)), 2) for q in (50, 90)]
               + [round(float(np.nanmax(dist[inside])), 2)],
               "rank_corr_box_side_vs_inverse_distance": round(rank_corr(side[ok], 1 / dist[ok]), 3) if ok.sum() > 100 else None}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
