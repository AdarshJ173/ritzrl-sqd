"""Choose the uphill rule of the frozen model, and the floor, radius and uphill rule of the safeguarded classical rival, on TRAINING
molecules only, half of the states stretched by 1.25 to 1.6. One process per --offset; combine with --show.

python scripts/v10_safe_tune.py --data data/v9/train.pkl --model results/v10/s2/model.pt --offset 0 --every 60 --out results/v10/safe_0.json"""
import argparse, glob, json, pickle, sys
sys.path.insert(0, ".")
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--model"); ap.add_argument("--offset", type=int, default=0); ap.add_argument("--every", type=int, default=1)
ap.add_argument("--out"); ap.add_argument("--show"); ap.add_argument("--set"); a = ap.parse_args(); M = (1, 2, 3, 6)
if a.show:
    rows = sum((json.load(open(f)) for f in sorted(glob.glob(a.show))), []); print(len(rows), "states", len({r["mol"] for r in rows}), "molecules")
    for name, g in (("all", rows), ("scale<=1.1", [r for r in rows if r["scale"] <= 1.1]), ("scale>=1.25", [r for r in rows if r["scale"] >= 1.25])):
        ks = sorted({k.rsplit(" m", 1)[0] for k in g[0]["e"]}); v = {k: [np.mean([(r["e"][f"{k} m{m}"] - r["no"]) * 1000 for r in g]) for m in M] for k in ks}
        z = {k: np.mean([(r["e"][f"{k} m3"] - r["no"]) * 1000 > -1e-3 for r in g]) for k in ks}
        print(name, len(g)); [print(f"   {k:28s}", " ".join(f"{x:+.3f}" for x in v[k]), f"  stands still at m=3: {z[k]:.0%}") for k in sorted(ks, key=lambda k: v[k][2] + v[k][3])[:16]]
    sys.exit()
import torch
from ritzrl.gpu import engine as E, frame as F, stepper as S, orbopt

pol = S.Stepper().cuda(); pol.load_state_dict(torch.load(a.model, map_location="cuda")); pol.eval(); rows = []
SET = json.loads(a.set) if a.set else [["model", dict(uphill=u)] for u in ("reset", "back", "tr")] + [["safe", dict(floor=f, radius=c, uphill=u)] for f in (0.01, 0.03, 0.1, 0.2) for c in (0.1, 0.3) for u in ("reset", "back")] \
    + [["lbfgs", dict(floor=f, max_kappa=c)] for f, c in ((0.01, 0.3), (0.01, 0.1), (0.03, 0.3), (0.2, 0.3))]
for d in pickle.load(open(a.data, "rb"))[a.offset :: a.every]:
    H = F.apply(None, E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]), 80, 1); e, C, idx = F.final_energy(H, 80); r = dict(mol=d["name"], scale=d["scale"], norb=d["norb"], no=e, e={})
    for k, v in SET:
        if k == "lbfgs":
            HH = [orbopt.optimise(H, e, C, idx, steps=m, cost=dict(solves=0), max_solves=m, **v)[0] for m in M]
        else:
            path = []; S.run(pol if k == "model" else None, H, e, C, idx, max(M), path=path, **v); HH = [path[m - 1].H for m in M]
        key = k + " " + " ".join(f"{x}" for x in v.values()); seen = {}
        for m, h in zip(M, HH):
            if id(h) not in seen:
                seen[id(h)] = F.final_energy(h, 80)[0]
            r["e"][f"{key} m{m}"] = seen[id(h)]
    rows.append(r); json.dump(rows, open(a.out, "w"))
