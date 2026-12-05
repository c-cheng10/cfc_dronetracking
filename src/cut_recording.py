"""Cut stretches out of a camera recording, keeping the original: a cut .raw, .json and .mp4 beside it.

python -m src.cut_recording runs/live/20261204-150109 --cut 0-80 195-205 720-730 820-860 900-920

Times are seconds from the recording's first event, the same as the replay's video time and its banner. Writes
<stamp>_cut.raw, <stamp>_cut.json and (if <stamp>.mp4 exists) <stamp>_cut.mp4, and the cut list to
experiments/recordings/<stamp>_cuts.json (in git; the recordings aren't).

- .raw: every event outside the cuts, with its original timestamp, so clock times logged during the session still
  line up (the cuts become gaps). OpenEB's metavision_file_cutter only cuts one stretch and restarts its timestamps,
  so the events are re-encoded with OpenEB's EVT2 encoder instead (the camera writes EVT3; both read the same). Events
  are written in time order; the camera's rare out-of-order timestamps (up to 4 ms back) are sorted, not changed.
- .json: the run's settings, plus the cuts and what the file is.
- .mp4: the rendered view (30 frames per second of event time) without the cut stretches.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ENCODER = Path(r"C:\dev_area\git\openeb\build\bin\Release\metavision_evt2_raw_file_encoder.exe")
OUT = Path("experiments/recordings")


def load(raw):
    from metavision_core.event_io import EventsIterator
    xs, ys, ps, ts = [], [], [], []
    for ev in EventsIterator(str(raw), delta_t=1_000_000):
        if len(ev):
            xs.append(ev["x"].astype(np.uint16)); ys.append(ev["y"].astype(np.uint16))
            ps.append(ev["p"].astype(np.uint8)); ts.append(ev["t"].astype(np.int64))
    x, y, p, t = (np.concatenate(v) for v in (xs, ys, ps, ts))
    o = np.argsort(t, kind="stable")
    return x[o], y[o], p[o], t[o]


def kept_mask(t, cuts_us):
    keep = np.ones(len(t), bool)
    for a, b in cuts_us:
        keep &= ~((t >= a) & (t < b))
    return keep


def write_raw(path, x, y, p, t, width, height, origin_us):
    """EVT2 .raw through OpenEB's encoder, from a CSV it reads (x,y,polarity,timestamp, geometry in the header).
    OpenEB's readers shift every timestamp by the file's first one, so one external-trigger event (not a camera event:
    EventsIterator never returns it) marks origin_us, the original recording's first event, and the kept events read
    back at their original times."""
    with tempfile.TemporaryDirectory() as tmp:
        csv, trig = Path(tmp) / "events.csv", Path(tmp) / "trigger.csv"
        with open(csv, "w", newline="") as f:
            f.write(f"%geometry:{width},{height}\n")
            for i in range(0, len(t), 2_000_000):
                np.savetxt(f, np.column_stack((x[i:i + 2_000_000], y[i:i + 2_000_000], p[i:i + 2_000_000], t[i:i + 2_000_000])),
                           fmt="%d", delimiter=",")
        trig.write_text(f"0,0,{origin_us}\n")
        r = subprocess.run([str(ENCODER), str(path), str(csv), str(trig)], capture_output=True, text=True)
        if r.returncode != 0 or not Path(path).exists():
            raise RuntimeError(f"encoder failed: {r.stdout}\n{r.stderr}")


def cut_video(src, dst, cuts_s):
    import cv2
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    k = kept = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        s = k / fps
        if not any(a <= s < b for a, b in cuts_s):
            out.write(frame)
            kept += 1
        k += 1
    out.release()
    return k, kept, fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stem", type=Path, help="runs/live/<stamp> (without extension)")
    ap.add_argument("--cut", nargs="+", required=True, metavar="A-B", help="seconds from the first event, e.g. 0-80")
    args = ap.parse_args()
    stem, stamp = args.stem, args.stem.name
    cuts_s = sorted(tuple(float(v) for v in c.split("-")) for c in args.cut)
    x, y, p, t = load(stem.with_suffix(".raw"))
    t0 = int(t[0])
    cuts_us = [(t0 + int(a * 1e6), t0 + int(b * 1e6)) for a, b in cuts_s]
    keep = kept_mask(t, cuts_us)
    settings = json.loads(stem.with_suffix(".json").read_text()) if stem.with_suffix(".json").exists() else {}
    from metavision_core.event_io import EventsIterator
    height, width = EventsIterator(str(stem.with_suffix(".raw"))).get_size()
    cut_raw = stem.parent / f"{stamp}_cut.raw"
    write_raw(cut_raw, x[keep], y[keep], p[keep], t[keep], width, height, t0)

    duration = (int(t[-1]) - t0) / 1e6
    edges = [0.0] + [v for c in cuts_s for v in c] + [duration]
    kept_s = [(a, b) for a, b in zip(edges[0::2], edges[1::2]) if b > a]
    record = {"source": stamp, "cut_raw": cut_raw.name, "seconds_from_first_event": True, "first_event_us": t0,
              "duration_s": round(duration, 3), "cut_s": cuts_s, "kept_s": [(round(a, 3), round(b, 3)) for a, b in kept_s],
              "cut_seconds": round(sum(b - a for a, b in cuts_s), 3), "events_original": int(len(t)),
              "events_kept": int(keep.sum()), "timestamps": "original; the cuts are gaps",
              "format": "EVT2, re-encoded with OpenEB's metavision_evt2_raw_file_encoder (the camera writes EVT3)"}
    (stem.parent / f"{stamp}_cut.json").write_text(json.dumps({**settings, "cut": record}, indent=2) + "\n")
    if stem.with_suffix(".mp4").exists():
        frames, kept, fps = cut_video(stem.with_suffix(".mp4"), stem.parent / f"{stamp}_cut.mp4", cuts_s)
        record["video"] = {"cut_mp4": f"{stamp}_cut.mp4", "frames_original": frames, "frames_kept": kept, "fps": fps}
        (stem.parent / f"{stamp}_cut.json").write_text(json.dumps({**settings, "cut": record}, indent=2) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{stamp}_cuts.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
