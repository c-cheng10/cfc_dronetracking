"""Score a CNN+GRU pair per window (exactly src.eval_silky.score_recording) and keep every row, per recording.
Usage: python runs/demo/score_pairs.py PAIR COND OUT.json NAME [NAME ...]   COND: native | silky
No training; reads data/FRED (native, frames halved as live_demo does) or data/FRED_silky/t1 (converted)."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import phase1_find as finder
from src.data import silky_convert as silky
from src import eval_silky as es
from src.live_demo import Pipeline

T1 = Path("data/FRED_silky/t1")
PAIRS = {"live": ("runs/phase3-2026-11-24/lr0.01/time_gru", "runs/fred-detector-phase3"),
         "thin": ("runs/silky-t1/thin-gru", "runs/silky-t1/thin-detector"),
         "control": ("runs/silky-t1/control-gru", "runs/silky-t1/control-detector"),
         "freq": ("runs/silky-t1/freq-gru", "runs/silky-t1/thin-detector"),
         "look": ("runs/silky-t1/look-gru", "runs/silky-t1/thin-detector"),
         "ours": ("runs/silky-t1/ours-gru", "runs/silky-t1/thin-detector")}

pair, cond, out, names = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
gru, det = PAIRS[pair]
if cond == "native":
    pipe = Pipeline("cnn", silky.FRED_W, silky.FRED_H, True, 1, None, gru, det)
else:
    pipe = Pipeline("cnn", silky.OUT_W, silky.OUT_H, False, 1, None, gru, det)
res = {"pair": pair, "cond": cond, "gru": gru, "detector": det, "threshold": pipe.threshold, "recordings": {}}
for name in names:
    s0 = time.time()
    if cond == "native":
        ev, tracks = es.load(finder.DATA, name), finder.load_tracks(name)
    else:
        ev, tracks = es.load(T1, name), silky.load_tracks(silky.sequence_root(T1, name))
    rows = es.score_recording(pipe, ev, tracks)
    res["recordings"][name] = {"t0_us": int(ev[2][0]), "t_end_us": int(ev[2][-1]), "rows": rows}
    s = es.summarise(rows)
    print(f"{pair} {cond} {name}: {s} ({time.time() - s0:.0f} s)", flush=True)
    out.write_text(json.dumps(res))
