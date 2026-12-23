"""Apply the pass bars of PREREGISTRATION_V6.md (part 2) and PREREGISTRATION_V7.md to the raw runs.
  python scripts/v7_verdict.py results/v6/confirm
Expects grid.json, grid_singlet.json, external_*.json, classical.json, classical_singlet.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])


def load(name):
    return json.loads((D / name).read_text())


def boot(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def table(rows):
    """{(start, pipeline, B): {(r, draw): row}}"""
    t = {}
    for x in rows:
        for pipe, d in x["m"].items():
            for B, v in d.items():
                t.setdefault((x["start"], pipe, int(B)), {})[(x["r"], x["draw"])] = v
    return t


def diff(t, a, b):
    keys = sorted(t[a])
    return np.array([t[a][k]["err"] - t[b][k]["err"] for k in keys]), keys


def bond_means(vals, keys):
    bonds = sorted({k[0] for k in keys})
    return np.array([np.mean([v for v, k in zip(vals, keys) if k[0] == r]) for r in bonds]), bonds


def fmt(ci):
    return f"{ci[0]:+.3f} mHa [95% {ci[1]:+.3f}, {ci[2]:+.3f}]"


un, sg = table(load("grid.json")), table(load("grid_singlet.json"))
NO, PT = "no+hb+asci", "pt2"

# Phase 6 primaries
d, keys = diff(sg, ("lucj", NO, 240), ("lucj", PT, 240))
bm, bonds = bond_means(d, keys)
ci = boot(d)
bad = sum(sg[("lucj", p, 240)][k]["s2"] > 0.01 for p in (NO, PT) for k in keys)
print(f"P1 singlet NO+HB+ASCI - PT2 @240: {fmt(ci)}; wins {int((bm < 0).sum())}/{len(bonds)} bonds; "
      f"rows with <S^2>>0.01: {bad}; {'PASS' if ci[2] < 0 and (bm < 0).sum() >= 5 and bad == 0 else 'FAIL'}")
d, keys = diff(sg, ("lucj", NO, 240), ("hfsd", NO, 240))
ci = boot(d)
print(f"P2 singlet lucj - hfsd @240: {fmt(ci)}; {'PASS (equivalent)' if -0.15 < ci[1] and ci[2] < 0.15 else 'FAIL'}")

# Phase 6 secondaries
bonds = sorted({k[0] for k in un[("lucj", PT, 240)]})
s2 = {(p, r): np.mean([v["s2"] for k, v in un[("lucj", p, 240)].items() if k[0] == r]) for p in (NO, PT) for r in bonds}
print("S1 unconstrained <S^2> per bond:", {f"{p} {r}": round(float(x), 3) for (p, r), x in s2.items()},
      "PASS" if max(s2[(PT, r)] for r in bonds) > 0.5 else "FAIL")
keys = [k for k in un[("lucj", PT, 240)] if k[0] >= 2.35]
cost = float(np.mean([sg[("lucj", PT, 240)][k]["err"] - un[("lucj", PT, 240)][k]["err"] for k in keys]))
print(f"S2 cost of spin purity r>=2.35: {cost:+.3f} mHa {'PASS' if cost > 0.5 else 'FAIL'}")
for other in ("uniform", "fci0"):
    for label, t in (("unconstrained", un), ("singlet", sg)):
        for p in (NO, PT):
            for B in (80, 240):
                ci = boot(diff(t, ("lucj", p, B), (other, p, B))[0])
                print(f"S3 {label} lucj - {other} {p} @{B}: {fmt(ci)} {'equivalent' if -0.15 < ci[1] and ci[2] < 0.15 else 'not shown'}")
d, keys = diff(un, ("lucj_asym", NO, 240), ("lucj_asym", PT, 240))
bm, b = bond_means(d, keys)
print(f"S4 asymmetric noise NO - PT2 @240: {fmt(boot(d))}; wins {int((bm < 0).sum())}/{len(b)} {'PASS' if (bm < 0).sum() >= 5 else 'FAIL'}")
ext = [x for f in sorted(D.glob("external_*.json")) for x in json.loads(f.read_text())]
ours = {(r, B): np.mean([v["err"] for k, v in un[("lucj", NO, B)].items() if k[0] == r]) for r in bonds for B in (160, 240)}
for B in (160, 240):
    w = sum(ours[(x["r"], B)] < np.mean([q[str(B)]["err"] for q in x["qiskit_sqd"].values()]) for x in ext)
    print(f"S5 beats qiskit-addon-sqd @{B}: {w}/{len(ext)} {'PASS' if w == 6 else 'FAIL'}")
w = 0
for x in ext:
    pt = next((p for p in x["pyscf_sci"] if min(p["n_a"], p["n_b"]) >= 240), None)
    if pt is not None:
        w += ours[(x["r"], 240)] < pt["err"]
    print(f"   r={x['r']} ours {ours[(x['r'], 240)]:.3f} pyscf-sci {pt}")
print(f"S5 beats PySCF selected CI @240: {w}/{len(ext)} {'PASS' if w >= 5 else 'FAIL'}")

print("\nMean error @240 (mHa), unconstrained | singlet")
for st in ("lucj", "lucj_asym", "fci0", "uniform", "hfsd"):
    for p in (PT, NO):
        print(f"  {st:9s} {p:11s} {np.mean([v['err'] for v in un[(st, p, 240)].values()]):6.3f} | "
              f"{np.mean([v['err'] for v in sg[(st, p, 240)].values()]):6.3f}")

# Phase 7: classical natural orbitals vs sample-derived, unit = bond (draws averaged)
for label, t, name in (("singlet", sg, "classical_singlet.json"), ("unconstrained", un, "classical.json")):
    rows = load(name)
    base, keys = [], sorted(t[("lucj", NO, 240)])
    for arm in ("mp2no:hfsd", "ccsdno:hfsd", "mp2no:lucj", "ccsdno:lucj"):
        for B in (80, 160, 240):
            mine = np.array([np.mean([x["m"][str(B)]["err"] for x in rows if x["arm"] == arm and x["r"] == r]) for r in bonds])
            ref = np.array([np.mean([v["err"] for k, v in t[("lucj", NO, B)].items() if k[0] == r]) for r in bonds])
            ci = boot(mine - ref)
            v = "NON-INFERIOR" if ci[2] < 0.10 else ("WORSE" if ci[1] > 0.10 else "UNRESOLVED")
            look = np.mean([x["m"][str(B)]["lookups"] for x in rows if x["arm"] == arm])
            look_ref = np.mean([v_["lookups"] for v_ in t[("lucj", NO, B)].values()])
            print(f"H7 {label} {arm:12s} @{B}: mean {mine.mean():.3f} vs {ref.mean():.3f}; diff {fmt(ci)} {v}; "
                  f"lookups {look / look_ref:.2f}x" + ("" if B < 240 else f"; per bond {np.round(mine - ref, 3).tolist()}"))
    print(f"   {label} unconverged CCSD rows:", sorted({x["r"] for x in rows if not x["converged"]}))

# Phase 7 H8/H9: L1 pi gauge
for label, fixed, default in (("unconstrained", "grid_l1.json", un), ("singlet", "grid_l1_singlet.json", sg)):
    f = table(load(fixed))
    d, keys = diff(f, ("lucj", NO, 240), ("lucj", PT, 240))
    bm, b = bond_means(d, keys)
    ci = boot(bm)
    print(f"H8 {label} L1 gauge NO - PT2 @240: {fmt(ci)}; wins {int((bm < 0).sum())}/{len(b)} "
          f"{'PASS' if ci[2] < 0 and (bm < 0).sum() >= 5 else 'FAIL'}; per bond {np.round(bm, 3).tolist()}")
    keys = sorted(f[("hfsd", PT, 240)])
    d = np.array([f[("hfsd", PT, 240)][k]["err"] - default[("hfsd", PT, 240)][k]["err"] for k in keys])
    bm, b = bond_means(d, keys)
    ci = boot(bm)
    print(f"H9 {label} PT2 L1 - default @240: {fmt(ci)} {'PASS' if ci[2] < 0 else 'FAIL'}; per bond {np.round(bm, 3).tolist()}")
