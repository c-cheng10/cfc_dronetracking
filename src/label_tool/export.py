"""Keyframes from the labelling tool -> the training format (FRED's layout, which every loader here reads).

python -m src.label_tool.export --check        # self-test, no data needed

The tool saves keyframes in experiments/labels/<stamp>.json. A keyframe is {"t": seconds, "box": [x1, y1, x2, y2]} in
the event camera's pixels, or {"t": seconds, "out": true}: the drone is gone from t until the next box. Between two
box keyframes the box moves linearly; after the last box keyframe of a run it holds until an "out" keyframe or the
end of the recording. Times are seconds from the original recording's first event (see prepare.py).

Training reads a recording as a FRED sequence directory, <root>/<split>/<num>/<num>/ (src/data/silky_convert.py):
  Event/events.npy   x, y uint16; p uint8; t uint32 us
  coordinates.txt    one line per annotated frame: "<t s>: x1, y1, x2, y2, <drone id>, <class>"
FRED annotates at 30 Hz and a frame without a drone has no line (src/data/fred_detection.py), and a window's box is
the union of its rows (phase1_find.gt_in_window). So the export samples the box every 1/30 s wherever a box is
shown, skips the stretches a cut .raw has no events in, clips each box to the sensor, and writes:
  data/ours/ours/<stamp digits>/<stamp digits>/{coordinates.txt, Event/events.npy, labels.json}   (sequence "ours/<digits>")
  experiments/labels/<stamp>_coordinates.txt                                                      (in git)
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

LABEL_RATE = 30
DATA_ROOT = Path("data/ours")
LABELS = Path("experiments/labels")
TRACK_ID = 1
CLASS_NAME = "DJI Mini 4K"


def keyframe_arrays(keyframes):
    """Sorted keyframes as (t_us int64 [n], boxes float [n, 4] with NaN rows for "out")."""
    kfs = sorted(keyframes, key=lambda k: k["t"])
    t = np.array([round(k["t"] * 1e6) for k in kfs], np.int64)
    boxes = np.array([k["box"] if not k.get("out") else [np.nan] * 4 for k in kfs], np.float64).reshape(-1, 4)
    return t, boxes


def boxes_at(keyframes, t_us):
    """Box shown at each time in t_us (int64), NaN where none. The same rule as the tool's boxAt()."""
    kt, kb = keyframe_arrays(keyframes)
    t_us = np.asarray(t_us, np.int64)
    out = np.full((len(t_us), 4), np.nan)
    if not len(kt):
        return out
    i = np.searchsorted(kt, t_us, side="right") - 1
    ok = i >= 0
    i0 = np.where(ok, i, 0)
    a = kb[i0]
    shown = ok & ~np.isnan(a[:, 0])
    j = np.minimum(i0 + 1, len(kt) - 1)
    has_next = ok & (i0 + 1 < len(kt)) & ~np.isnan(kb[j][:, 0])
    span = np.maximum(kt[j] - kt[i0], 1)
    u = np.clip((t_us - kt[i0]) / span, 0, 1)[:, None]
    interp = np.where(has_next[:, None], a + (kb[j] - a) * u, a)
    out[shown] = interp[shown]
    return out


def sample(keyframes, duration_s, cuts_s=(), width=640, height=480, rate=LABEL_RATE):
    """(t_us [m], boxes [m, 4]) every 1/rate s from 0 to duration_s wherever a box is shown, outside the cuts, each
    box clipped to the sensor; boxes under 1 px after clipping are dropped."""
    grid = np.round(np.arange(0, int(duration_s * rate) + 1) * (1e6 / rate)).astype(np.int64)
    b = boxes_at(keyframes, grid)
    keep = ~np.isnan(b[:, 0])
    for a, z in cuts_s:
        keep &= ~((grid >= a * 1e6) & (grid < z * 1e6))
    b = np.stack([np.clip(np.minimum(b[:, 0], b[:, 2]), 0, width), np.clip(np.minimum(b[:, 1], b[:, 3]), 0, height),
                  np.clip(np.maximum(b[:, 0], b[:, 2]), 0, width), np.clip(np.maximum(b[:, 1], b[:, 3]), 0, height)], 1)
    keep &= (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)
    return grid[keep], b[keep]


def coordinates_text(t_us, boxes, class_name=CLASS_NAME, track_id=TRACK_ID):
    return "".join(f"{t / 1e6:.6f}: {b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}, {b[3]:.1f}, {track_id}, {class_name}\n"
                   for t, b in zip(t_us, boxes))


def runs(keyframes):
    """Number of stretches with a box shown (a run starts at a box keyframe that follows nothing or an "out")."""
    n, shown = 0, False
    for k in sorted(keyframes, key=lambda k: k["t"]):
        if k.get("out"):
            shown = False
        elif not shown:
            n, shown = n + 1, True
    return n


def export(project, session, events_npy, class_name=CLASS_NAME, data_root=DATA_ROOT, labels_dir=LABELS):
    """Write the training files for one labelled recording (module docstring). Returns a summary."""
    stamp = session["stamp"]
    digits = stamp.replace("-", "")
    keyframes = project.get("keyframes", [])
    t_us, boxes = sample(keyframes, session["duration_s"], session.get("cuts_s", ()), session["width"],
                         session["height"])
    text = coordinates_text(t_us, boxes, class_name)
    seq = Path(data_root) / "ours" / digits / digits
    (seq / "Event").mkdir(parents=True, exist_ok=True)
    (seq / "coordinates.txt").write_text(text)
    events_dst = seq / "Event" / "events.npy"
    if not events_dst.exists() or events_dst.stat().st_size != Path(events_npy).stat().st_size:
        shutil.copyfile(events_npy, events_dst)
    Path(labels_dir).mkdir(parents=True, exist_ok=True)
    (Path(labels_dir) / f"{stamp}_coordinates.txt").write_text(text)
    summary = {"sequence": f"ours/{digits}", "rows": int(len(t_us)), "labelled_s": round(len(t_us) / LABEL_RATE, 2),
               "box_keyframes": sum(1 for k in keyframes if not k.get("out")),
               "out_keyframes": sum(1 for k in keyframes if k.get("out")), "runs": runs(keyframes),
               "class": class_name, "rate_hz": LABEL_RATE, "raw": session["raw"],
               "sensor": [session["width"], session["height"]],
               "box_px": {"median_w": round(float(np.median(boxes[:, 2] - boxes[:, 0])), 1) if len(boxes) else None,
                          "median_h": round(float(np.median(boxes[:, 3] - boxes[:, 1])), 1) if len(boxes) else None},
               "files": [str(seq / "coordinates.txt"), str(events_dst), str(seq / "labels.json"),
                         str(Path(labels_dir) / f"{stamp}_coordinates.txt")]}
    (seq / "labels.json").write_text(json.dumps({"export": summary, "project": project}, indent=1) + "\n")
    return summary


def _check():
    kf = [{"t": 1.0, "box": [100, 100, 120, 110]},
          {"t": 2.0, "box": [200, 100, 220, 110]},          # moves 100 px right in 1 s
          {"t": 3.0, "out": True},                          # gone at 3 s
          {"t": 5.0, "box": [630, 470, 650, 490]}]          # holds to the end, half off the sensor
    b = boxes_at(kf, np.array([0, 1_000_000, 1_500_000, 2_500_000, 3_000_000, 4_000_000, 5_000_000, 9_000_000]))
    assert np.isnan(b[0]).all()                                         # before the first keyframe
    assert np.allclose(b[1], [100, 100, 120, 110]) and np.allclose(b[2], [150, 100, 170, 110])
    assert np.allclose(b[3], [200, 100, 220, 110])                      # held after the last box of a run
    assert np.isnan(b[4]).all() and np.isnan(b[5]).all()                # out at 3 s, until the next box
    assert np.allclose(b[6], b[7])                                      # held to the end
    t, bx = sample(kf, 6.0, cuts_s=[(1.5, 1.6)])
    assert t[0] == 1_000_000 and np.allclose(bx[0], [100, 100, 120, 110])
    assert not ((t >= 1_500_000) & (t < 1_600_000)).any()              # cut stretch skipped
    assert not ((t >= 3_000_000) & (t < 5_000_000)).any()              # out stretch skipped
    assert np.allclose(bx[-1], [630, 470, 640, 480])                    # clipped to the sensor
    n = len(t)
    assert n == (60 - 3) + 31, n                                        # 1.0 to 3.0 s less 3 cut rows, 5.0 to 6.0 s
    line = coordinates_text(t[:1], bx[:1]).strip()
    assert line == "1.000000: 100.0, 100.0, 120.0, 110.0, 1, DJI Mini 4K", line
    assert runs(kf) == 2
    print(f"ok: interpolation, hold, out, cuts and clipping; {n} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    if ap.parse_args().check:
        _check()
