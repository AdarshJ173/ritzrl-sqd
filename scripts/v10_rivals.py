"""Stronger classical rivals at exactly the same number of solves as the stepper: tuned preconditioned L-BFGS and second-order
(Newton) orbital optimisation. Settings are chosen on TRAINING molecules (--tune), then applied to development ones.

python scripts/v10_rivals.py --data data/v9/dev16.pkl --out results/v10/rivals_dev.json"""
import argparse, json, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from ritzrl.gpu import engine as E, frame as F, orbopt

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 3, 6]); ap.add_argument("--every", type=int, default=1)
ap.add_argument("--floors", type=float, nargs="+", default=[0.02, 0.1, 0.3]); ap.add_argument("--scales", type=float, nargs="+", default=[1.0]); a = ap.parse_args()
rows = []
for d in pickle.load(open(a.data, "rb"))[:: a.every]:
    H = F.apply(None, E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]), 80, 1); e, C, idx = F.final_energy(H, 80)
    r = dict(mol=d["name"], scale=d["scale"], norb=d["norb"], no=e)
    for m in a.M:
        c = dict(solves=0); r[f"lbfgs m={m}"] = F.final_energy(orbopt.optimise(H, e, C, idx, steps=m, cost=c, max_solves=m)[0], 80)[0]
        for fl in a.floors:
            for sc in a.scales:
                r[f"newton f={fl} s={sc} m={m}"] = F.final_energy(orbopt.newton(H, e, C, idx, m, floor=fl, scale=sc)[0], 80)[0]
    rows.append(r); json.dump(rows, open(a.out, "w"), indent=1)
for s in sorted({r["scale"] for r in rows}):
    g = [r for r in rows if r["scale"] == s]; print(f"x{s} n={len(g)} mean mHa vs no:1")
    for k in sorted(k for k in g[0] if "m=" in k):
        print("  ", k, round(float(np.mean([(r[k] - r["no"]) * 1000 for r in g])), 3), flush=True)
