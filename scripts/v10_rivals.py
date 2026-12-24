"""Stronger classical rivals at exactly the same number of solves as the stepper: tuned preconditioned L-BFGS and second-order
(Newton) orbital optimisation. Settings are chosen on TRAINING molecules (--tune), then applied to development ones.

python scripts/v10_rivals.py --data data/v9/dev16.pkl --out results/v10/rivals_dev.json"""
import argparse, json, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from ritzrl.gpu import engine as E, frame as F, orbopt

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 3, 6]); ap.add_argument("--every", type=int, default=1)
ap.add_argument("--floors", type=float, nargs="+", default=[0.003, 0.01, 0.03, 0.1, 0.2]); ap.add_argument("--caps", type=float, nargs="+", default=[0.1, 0.3])
ap.add_argument("--offset", type=int, default=0); ap.add_argument("--only", nargs="+", help="e.g. lbfgs:0.01:0.3"); ap.add_argument("--pool", type=int, default=0); ap.add_argument("--top", type=int, default=99); a = ap.parse_args()
SET = [("lbfgs", dict(floor=f, max_kappa=c)) for f in a.floors for c in a.caps] + [("newton", dict(floor=f, exact=True, max_kappa=c, mem=0)) for f in a.floors for c in a.caps] \
    + [("newton+bfgs", dict(floor=f, exact=True, max_kappa=c)) for f in a.floors for c in a.caps]
if a.only:
    SET = [(k, dict(floor=float(f), max_kappa=float(c), **({} if k == "lbfgs" else dict(exact=True)), **(dict(mem=0) if k == "newton" else {}))) for k, f, c in (x.split(":") for x in a.only)]
rows = []
for d in pickle.load(open(a.data, "rb"))[a.offset :: a.every]:
    H = F.apply(None, E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]), 80, 1); e, C, idx = F.final_energy(H, 80)
    r = dict(mol=d["name"], scale=d["scale"], norb=d["norb"], no=e, sec={})
    for m in a.M:
        for k, v in SET:
            c = dict(solves=0); torch.cuda.synchronize(); t = time.time(); o = orbopt.optimise(H, e, C, idx, steps=m, cost=c, max_solves=m, **v); torch.cuda.synchronize()
            key = f"{k} f={v['floor']} c={v['max_kappa']} m={m}"; r["sec"][key] = time.time() - t; r[key] = F.final_energy(o[0], 80)[0]
    rows.append(r); json.dump(rows, open(a.out, "w"), indent=1)
for s in sorted({r["scale"] for r in rows}) if not a.pool else [None]:
    g = [r for r in rows if s is None or r["scale"] == s]; print(f"x{s} n={len(g)} mean mHa vs no:1 [seconds]")
    for m in a.M:
        ks = [k for k in g[0] if k.endswith(f" m={m}")]; mean = {k: float(np.mean([(r[k] - r["no"]) * 1000 for r in g])) for k in ks}
        for k in sorted(ks, key=mean.get)[: a.top]:
            print("  ", k, round(mean[k], 3), f"[{np.mean([r['sec'][k] for r in g]):.3f}]", flush=True)
