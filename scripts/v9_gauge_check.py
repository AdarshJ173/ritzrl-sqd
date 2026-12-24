"""Development molecules: natural orbitals with and without the L1 orientation fix, against full orbital optimisation.
Also times one growth. python scripts/v9_gauge_check.py --data data/v9/dev16.pkl --out results/v9/gauge_dev.json"""
import argparse, json, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from ritzrl.gpu import engine as E, frame as F, orbopt

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--K", type=int, default=80); ap.add_argument("--opt", type=int, default=1); a = ap.parse_args()
rows = []
for d in pickle.load(open(a.data, "rb")):
    H = E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]); r = dict(mol=d["name"], scale=d["scale"]); t0 = time.time()
    r["pt2"] = E.grow(H, [a.K])[0][a.K][0]
    for tag, g in (("no", False), ("no_l1", True)):
        F.GAUGE = g; HT = H
        for T in (1, 2):
            HT = F.apply(None, HT, a.K, 1); torch.cuda.synchronize(); t = time.time(); r[f"{tag}_T{T}"] = F.final_energy(HT, a.K)[0]; r["grow_sec"] = time.time() - t
            if tag == "no_l1" and T == 1:
                H1 = HT
    if a.opt:
        r["opt"] = orbopt.alternate(H1, a.K, rounds=3)[0][1]
    r["sec"] = time.time() - t0; rows.append(r); json.dump(rows, open(a.out, "w"), indent=1)
    print(r["mol"], r["scale"], {k: round((v - r["no_T1"]) * 1000, 2) for k, v in r.items() if k not in ("mol", "scale", "sec", "grow_sec")}, f"{r['sec']:.0f}s grow {r['grow_sec']:.2f}s", flush=True)
for sc in sorted({r["scale"] for r in rows}):
    print(sc, {k: round(float(np.mean([(r[k] - r["no_T1"]) * 1000 for r in rows if r["scale"] == sc])), 2) for k in ("pt2", "no_l1_T1", "no_T2", "no_l1_T2", "opt") if k in rows[0]})
