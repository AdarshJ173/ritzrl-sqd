"""The Phase 9 comparison at equal solves. Same start, same natural-orbital frame, same regrowth for every arm; only the m extra
solves in the middle differ. Saves energies, solves and seconds for every molecule. Used for development checks and, once, for the
locked test (PREREGISTRATION_V9.md).

python scripts/v10_test.py --data data/v9/dev16.pkl --models results/v10/s1/model.pt --out results/v10/check_dev.json"""
import argparse, json, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from ritzrl.gpu import engine as E, frame as F, orbopt, stepper as S

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--M", type=int, nargs="+", default=[1, 2, 3, 6]); ap.add_argument("--K", type=int, default=80); ap.add_argument("--hidden", type=int, default=64)
ap.add_argument("--rivals", default="[[\"lbfgs\", {}]]", help="JSON list of [name, settings for orbopt.optimise]")
ap.add_argument("--safe", default="[[\"safe01\", {\"floor\": 0.01}]]", help="JSON list of [name, settings for the safeguarded classical arm]"); ap.add_argument("--uphill", default="reset")
ap.add_argument("--extra", type=int, default=1, help="also run pt2, heat-bath, ASCI, iterated natural orbitals and long optimisation"); ap.add_argument("--shard", default="0/1", help="i/n: only every n-th case, starting at i"); a = ap.parse_args()
pols = []
for f in a.models:
    p = S.Stepper(a.hidden).cuda(); p.load_state_dict(torch.load(f, map_location="cuda")); p.eval(); pols.append(p)
rivals = json.loads(a.rivals); safe = json.loads(a.safe); rows = []


def timed(f):
    torch.cuda.synchronize(); t = time.time(); o = f(); torch.cuda.synchronize(); return o, time.time() - t


data = pickle.load(open(a.data, "rb")); _i, _n = map(int, a.shard.split("/")); data = data[_i::_n]
for w in (0, 0)[: 2 if a.extra else 0]:  # warm-up, so that table building and compilation are in nobody's time
    d = data[w]; H = F.apply(None, E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]), 80, 1); e, C, i = F.final_energy(H, a.K); S.run(pols[0], H, e, C, i, 2)
for d in data:
    H0 = E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]); st = None if d.get("start") is None else H0.T.idx(d["start"])
    c0 = dict(solves=0, lookups=0); (H, tb) = timed(lambda: F.apply(None, H0, a.K, 1, c0, start=st)); ((e, C, idx), ts) = timed(lambda: F.final_energy(H, a.K, cost=c0))
    r = dict(mol=d["name"], formula=d["formula"], family=d["family"], scale=d["scale"], norb=d["norb"], K=a.K, quantum_start=st is not None, e_hf=d["e_hf"],
             e=dict(no1=e), solves=dict(no1=c0["solves"]), sec=dict(no1=tb + ts), mid_sec={}, mid_e={})

    def record(k, HH, used, sec, mid):
        c = dict(solves=0, lookups=0); (o, t) = timed(lambda: F.final_energy(HH, a.K, cost=c)); r["e"][k] = o[0]
        r["solves"][k] = c0["solves"] + used + c["solves"]; r["sec"][k] = tb + ts + sec + t; r["mid_sec"][k] = sec; r["mid_e"][k] = float(mid)  # mid_e: turned orbitals, strings not yet re-chosen

    for m in a.M:
        for name, kw in rivals:
            c = dict(solves=0); (o, t) = timed(lambda: orbopt.optimise(H, e, C, idx, steps=m, cost=c, max_solves=m, **kw)); record(f"{name}:{m}", o[0], c["solves"], t, o[1])
        # safe*: pol=None, the safeguarded classical optimiser (tuned L-BFGS turn in a trust radius, no line search, so no solve is wasted)
        for j, p, kw in [(n, None, k) for n, k in safe] + [(f"ritzrl{j}", p, dict(uphill=a.uphill)) for j, p in enumerate(pols)]:
            c = dict(solves=0)
            (o, t) = timed(lambda: S.run(p, H, e, C, idx, m, c, **kw))
            record(f"{j}:{m}", o.H, c["solves"], t, o.e)
    if a.extra:
        for k in ("pt2", "hb"):
            (o, t) = timed(lambda: E.grow(H0, [a.K], rule=k, start=st)); r["e"][k] = o[0][a.K][0]; r["solves"][k] = o[1]["solves"]; r["sec"][k] = t
        c = dict(solves=0, lookups=0); (o, t) = timed(lambda: F.final_energy(H0, a.K, cost=c, start=st)); r["e"]["hb+asci"] = o[0]; r["solves"]["hb+asci"] = c["solves"]; r["sec"]["hb+asci"] = t
        for T in (2, 3):
            c = dict(solves=0, lookups=0); (HH, t) = timed(lambda: F.apply(None, H0, a.K, T, c, start=st)); (o, t2) = timed(lambda: F.final_energy(HH, a.K, cost=c))
            r["e"][f"no{T}"] = o[0]; r["solves"][f"no{T}"] = c["solves"]; r["sec"][f"no{T}"] = t + t2
        c = dict(solves=0); (o, t) = timed(lambda: orbopt.optimise(H, e, C, idx, steps=60, cost=c, max_solves=60, **rivals[0][1])); record(f"{rivals[0][0]}:60", o[0], c["solves"], t, o[1])
    rows.append(r); json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)
for sc in sorted({r["scale"] for r in rows}):
    g = [r for r in rows if r["scale"] == sc]; print(f"x{sc} n={len(g)}   mHa vs no1 [solves] (middle seconds)")
    for k in g[0]["e"]:
        v = [(r["e"][k] - r["e"]["no1"]) * 1000 for r in g if k in r["e"]]
        print(f"   {k:14s} {np.mean(v):+7.3f} [{np.mean([r['solves'][k] for r in g]):.0f}] ({np.mean([r['mid_sec'].get(k, float('nan')) for r in g]):.3f})", flush=True)
