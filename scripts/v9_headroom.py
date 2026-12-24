"""Headroom before any training: how far below heat-bath, PT2, ASCI and natural orbitals could a perfect choice of
orbital frame plus strings go, at the same number of strings? Development molecules only.

python scripts/v9_headroom.py --norb 16 --sizes 80 240 --mols N2:1.10 N2:1.80 --out results/v9/headroom16.json"""
import argparse, json, os, sys, time
sys.path.insert(0, ".")
import torch
from ritzrl.gpu import engine as E, mols, orbopt

ap = argparse.ArgumentParser()
ap.add_argument("--norb", type=int, default=16); ap.add_argument("--sizes", type=int, nargs="+", default=[80, 240])
ap.add_argument("--mols", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=4); a = ap.parse_args()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
res = []
for spec in a.mols:
    name, r = spec.split(":"); m = mols.build(name, float(r), a.norb)
    H = E.Ham(m["h1"], m["h2"], m["nel"], "cuda", m["ecore"])
    for K in a.sizes:
        t0 = time.time(); rec = dict(mol=name, r=float(r), norb=a.norb, K=K, e_hf=m["e_hf"], e={}, sec={})

        def put(k, e, t):
            rec["e"][k] = e; rec["sec"][k] = round(time.time() - t, 2)
        for tag, HH in (("", H),):
            for rule in ("hb", "pt2"):
                t = time.time(); o, _ = E.grow(HH, [K], rule=rule); put(rule, o[K][0], t)
                t = time.time(); e, C, i = E.keep_top(HH, *o[K]); put(rule + "+asci", e, t)
        U, _ = E.natural_orbitals(H, C, i); HN = H.rotated(U)
        for rule in ("hb", "pt2"):
            t = time.time(); o, _ = E.grow(HN, [K], rule=rule); put("no+" + rule, o[K][0], t)
            t = time.time(); e, C, i = E.keep_top(HN, *o[K]); put(f"no+{rule}+asci", e, t)
        HI = HN
        for it in range(3):  # iterated natural orbitals
            U, _ = E.natural_orbitals(HI, C, i); HI = HI.rotated(U)
            t = time.time(); o, _ = E.grow(HI, [K], rule="hb", asci=True); e, C, i = o[K]; put(f"no{it+2}+hb+asci", e, t)
        t = time.time(); best, hist = orbopt.alternate(HN, K, rounds=a.rounds); put("opt", best[1], t); rec["opt_hist"] = hist
        rec["U_opt_minus_1"] = float((best[4] - torch.eye(a.norb, device="cuda", dtype=E.DT)).norm())
        ref = rec["e"]["pt2"]
        res.append(rec); json.dump(res, open(a.out, "w"), indent=1)
        print(name, r, "K", K, {k: round((v - ref) * 1000, 2) for k, v in rec["e"].items()}, "corr", round((ref - m["e_hf"]) * 1000, 1), f"{time.time()-t0:.0f}s", flush=True)
