"""src/eval_silky.py's scoring, binned by drone size in our camera's pixels (1.875 mrad each).

python -m src.eval_silky_sizes --converted data/FRED_silky/t1 --out runs/eval-silky/t1_sizes_train.json
python -m src.eval_silky_sizes --converted data/FRED_silky/t1 --sequences phase3-val --out runs/eval-silky/t1_sizes_val.json

Same windows, pipelines and hit rule as eval_silky. A drone window's size is the largest drone's swept-box side. In
the as_trained condition that side is in FRED pixels, so it is divided by silky.FACTOR to put both conditions on our
camera's scale; a window then sits in the same bin in both conditions, up to box rounding. For reference, a 0.3 m
drone is 16 px across at 10 m and 8 px at 20 m on our camera. Per-window rows are saved too, for other cuts later.
"""

import argparse
import json
from pathlib import Path

from src import eval_silky as ev
from src import phase1_find as finder
from src.data import silky_convert as silky

BINS = ((0, 10), (10, 20), (20, 32), (32, 64), (64, 10_000))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--converted", type=Path, required=True)
    ap.add_argument("--sequences", nargs="+", default=["phase3-train"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    names = silky.sequences(args.sequences)
    pipes = ev.pipelines()
    rows = {c: [] for c in ev.CONDITIONS}
    for name in names:
        for cond in ev.CONDITIONS:
            if cond == "as_trained":
                data, tracks, scale = ev.load(finder.DATA, name), finder.load_tracks(name), silky.FACTOR
            else:
                data, tracks, scale = ev.load(args.converted, name), silky.load_tracks(silky.sequence_root(args.converted, name)), 1
            for r in ev.score_recording(pipes[cond], data, tracks):
                r["sequence"], r["side_ours"] = name, None if r["side"] is None else r["side"] / scale
                rows[cond].append(r)
        print(name, "done", flush=True)

    result = {"converted": str(args.converted), "sequences": names, "bins_px": BINS, "conditions": {}}
    for cond, rs in rows.items():
        drone = [r for r in rs if r["classes"]]
        per_bin = {}
        for lo, hi in BINS:
            sub = [r for r in drone if lo <= r["side_ours"] < hi]
            s = ev.summarise(sub)                       # false alarms need non-drone windows: pooled below
            per_bin[f"{lo}-{hi}"] = {k: s[k] for k in ("drone_windows", "boxed_on_drone", "gru_fired_on_drone",
                                                       "confirmed_on_drone", "median_score_on_drone")}
        result["conditions"][cond] = {"all": ev.summarise(rs), "by_side": per_bin}
    print(json.dumps({c: v["by_side"] for c, v in result["conditions"].items()}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    args.out.with_suffix(".rows.json").write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main()
