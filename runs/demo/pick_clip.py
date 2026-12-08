"""Per-recording scores and the best 20-60 s clip from runs/demo/<pair>_<cond>.json (rows from score_pairs.py).
Window i covers [i*0.25 s, i*0.25 s + 0.5 s) of recording time. Clip rules: drone in >= 95% of windows, zero false
alarms (single-window GRU alarm or voted with the box on no labelled drone), then the highest confirmed share."""
import json, sys
import numpy as np

HOP = 0.25
res = json.load(open(sys.argv[1]))
best = []
print(f"{'rec':10s} {'min':>5s} {'drone%':>6s} {'boxed':>6s} {'fired':>6s} {'conf':>6s} {'FA/min':>6s} {'vFA/min':>7s} {'side':>5s}")
for name, r in res["recordings"].items():
    rows = r["rows"]; n = len(rows)
    drone = np.array([bool(x["classes"]) for x in rows])
    on = np.array([x["on_drone"] for x in rows]); onany = np.array([x["on_any"] for x in rows])
    alarm = np.array([x["alarm"] for x in rows]); voted = np.array([x["voted"] for x in rows])
    conf = on & voted; fa = alarm & ~onany; vfa = voted & ~onany
    side = np.array([x["side"] if x["side"] else np.nan for x in rows])
    mins = n * HOP / 60
    print(f"{name:10s} {mins:5.1f} {drone.mean():6.1%} {(on[drone].mean() if drone.any() else 0):6.1%} "
          f"{((on & alarm)[drone].mean() if drone.any() else 0):6.1%} {(conf[drone].mean() if drone.any() else 0):6.1%} "
          f"{fa.sum() / mins:6.2f} {vfa.sum() / mins:7.2f} {np.nanmedian(side) if drone.any() else 0:5.0f}")
    cs = lambda a: np.concatenate([[0], np.cumsum(a)])
    D, C, F, S = cs(drone), cs(conf & drone), cs(fa | vfa), np.nan_to_num(side)
    for L in range(80, 241, 4):                       # 20-60 s
        for a in range(0, n - L + 1, 2):
            b = a + L; nd = D[b] - D[a]
            if nd < 0.95 * L or F[b] - F[a] > 0:
                continue
            best.append((float((C[b] - C[a]) / nd), L * HOP, name, a * HOP, b * HOP + 0.25,
                         float(np.median(side[a:b][~np.isnan(side[a:b])])), int(C[b] - C[a]), int(nd)))
best.sort(key=lambda z: (-round(z[0], 3), -z[1]))
seen = set(); print("\nbest clips (confirmed share of drone windows, length s, rec, start s, end s, median side px, conf, drone windows)")
for z in best:
    if z[2] in seen: continue
    seen.add(z[2]); print(f"{z[0]:.3f} {z[1]:5.1f} {z[2]:10s} {z[3]:7.2f} {z[4]:7.2f} side {z[5]:5.0f}  {z[6]}/{z[7]}")
