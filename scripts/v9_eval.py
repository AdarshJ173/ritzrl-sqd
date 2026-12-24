"""Every arm at the same number of strings, with the number of subspace solves each one used.

Arms: pt2, hb, hb+asci in canonical orbitals; no:T = T rounds of natural orbitals with the angle fix; lbfgs:m = no:1 then m
orbital-optimisation solves at fixed strings, then regrow; grad:a = no:1 plus one scaled gradient turn; model:T = the frozen
policy for T rounds; model+lbfgs:m; opt = alternate selection and optimisation (expensive target).
python scripts/v9_eval.py --data data/v9/dev16.pkl --model results/v9/run5/model.pt --K 80 --out results/v9/eval_dev.json"""
import argparse, json, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from ritzrl.gpu import engine as E, frame as F, orbopt

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model"); ap.add_argument("--arch", default="net"); ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--K", type=int, nargs="+", default=[80]); ap.add_argument("--K0", type=int, default=80)
ap.add_argument("--arms", nargs="+", default=["pt2", "hb", "hb+asci", "no:1", "no:2", "no:3", "lb0:3", "lb0:6", "lb0:12", "lb0:24", "grad:1.0", "lbfgs:3", "lbfgs:6",
                                             "lbfgs:12", "lbfgs:24", "model:1", "model:2", "model:3", "model+lbfgs:6", "opt"])
a = ap.parse_args()
pol = None
if a.model:
    pol = F.make_policy(a.arch, a.hidden).cuda(); pol.load_state_dict(torch.load(a.model, map_location="cuda"))


def frame(arm, H, K, cost):
    """Returns the Hamiltonian in the frame the arm chooses."""
    k, _, v = arm.partition(":")
    if k == "no":
        return F.apply(None, H, a.K0, int(v), cost)
    if k == "model":
        return F.apply(pol, H, a.K0, int(v), cost)
    if k in ("lbfgs", "model+lbfgs"):
        H = F.apply(pol if "model" in k else None, H, a.K0, 1, cost)
        e, C, idx = F.final_energy(H, a.K0, cost=cost); c = dict(solves=0)
        lim = int(v)
        while c["solves"] < lim:  # stop on the number of solves, not steps
            before = c["solves"]; H, e, C, idx, _, tr = orbopt.optimise(H, e, C, idx, steps=max(1, lim - before), cost=c, max_solves=lim)
            if len(tr) < 2 or c["solves"] >= lim:
                break
        cost["solves"] += c["solves"]; return H
    if k == "lb0":  # the cheapest classical route: optimise from the canonical seed directly, then regrow once
        e, C, idx = F.final_energy(H, a.K0, cost=cost); c = dict(solves=0)
        H, e, C, idx, _, _ = orbopt.optimise(H, e, C, idx, steps=60, cost=c, max_solves=int(v)); cost["solves"] += c["solves"]; return H
    if k == "loc":  # split-localised natural orbitals, no extra solves. v = threshold: only orbitals this close to full or empty turn
        e, C, idx = F.final_energy(H, a.K0, cost=cost); Hn, n, A, _ = F.no_frame(H, C, idx); t = float(v)
        nn = n.cpu().numpy(); return F.boys(Hn, n, [[i for i in range(len(nn)) if nn[i] > 2 - t], [i for i in range(len(nn)) if nn[i] < t]])[0]
    if k == "grad":
        e, C, idx = F.final_energy(H, a.K0, cost=cost); Hn, n, A, _ = F.no_frame(H, C, idx)
        d = orbopt.hess_diag(Hn, torch.diag(n)); kap = torch.clamp(-float(v) * A / d, -0.3, 0.3)
        return Hn.rotated(torch.linalg.matrix_exp(0.5 * (kap - kap.T)))
    return H


rows = []
for d in pickle.load(open(a.data, "rb")):
    H = E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"])
    for K in a.K:
        r = dict(mol=d["name"], scale=d["scale"], norb=d["norb"], K=K, e={}, solves={}, sec={})
        for arm in a.arms:
            if "model" in arm and pol is None:
                continue
            c = dict(solves=0, lookups=0); t = time.time()
            if arm in ("pt2", "hb"):
                o, c = E.grow(H, [K], rule=arm); e = o[K][0]
            elif arm == "opt":
                b, _ = orbopt.alternate(F.apply(None, H, a.K0, 1, c), K, rounds=3, cost=c); e = b[1]
            else:
                e = F.final_energy(frame(arm, H, K, c), K, cost=c)[0]
            r["e"][arm] = e; r["solves"][arm] = c["solves"]; r["sec"][arm] = round(time.time() - t, 3)
        rows.append(r); json.dump(rows, open(a.out, "w"), indent=1)
ref = "no:1"
for K in a.K:
    for sc in sorted({r["scale"] for r in rows}):
        g = [r for r in rows if r["K"] == K and r["scale"] == sc]
        print(f"K={K} x{sc} n={len(g)}  mean mHa vs {ref} (wins) [mean solves]")
        for arm in g[0]["e"]:
            v = [(r["e"][arm] - r["e"][ref]) * 1000 for r in g]
            print(f"   {arm:15s} {np.mean(v):+7.2f}  median {np.median(v):+6.2f}  {sum(x < -0.01 for x in v)}/{len(v)}  [{np.mean([r['solves'][arm] for r in g]):.0f}]", flush=True)
