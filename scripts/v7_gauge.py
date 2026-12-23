"""Phase 7: how much does the arbitrary orientation of degenerate pi orbitals move the errors?

N2 has degenerate pi pairs; any rotation inside a pair is an equally valid orbital basis with the same FCI
energy, but the closed-shell string subspace (and therefore every method's error) changes. For each geometry
rotate each pair by a random angle and run PT2 growth and the classical natural-orbital pipeline (hf:1:80).
"l1" is a deterministic classical gauge fix: the pair angles that minimise sum |(pq|rs)|.
  python scripts/v7_gauge.py --data-dir data/v7dev --out x.json --gauges 8 --workers 24
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def pairs(space, tol=1e-4):
    e, out, i = space.mo_energy, [], 0
    while i < space.norb - 1:
        if abs(e[i + 1] - e[i]) < tol:
            out.append((i, i + 1)); i += 2
        else:
            i += 1
    return out


def rot(n, prs, angles):
    U = np.eye(n)
    for (i, j), t in zip(prs, angles):
        U[i, i] = U[j, j] = np.cos(t); U[i, j] = -np.sin(t); U[j, i] = np.sin(t)
    return U


def l1(h2, U):
    return float(np.abs(np.einsum("pqrs,pi,qj,rk,sl->ijkl", h2, U, U, U, U, optimize=True)).sum())


def l1_angles(space, prs, step=2.0, sweeps=3):
    """Coordinate-descent over pair angles in [0, 90) degrees."""
    ang = np.zeros(len(prs))
    grid = np.radians(np.arange(0, 90, step))
    for _ in range(sweeps):
        for k in range(len(prs)):
            vals = []
            for t in grid:
                a = ang.copy(); a[k] = t
                vals.append(l1(space.h2, rot(space.norb, prs, a)))
            ang[k] = grid[int(np.argmin(vals))]
    return ang


def job(args):
    data_dir, r, gauge = args
    from ritzrl.methods import K0
    from ritzrl.v4.refinement import Ledger, keep_top
    from v5_confirm import hfsd_start
    from v5_natorb import rdm1, rotate
    from v6_sampler import grow_snap
    with open(Path(data_dir) / f"N2_{r:.3f}.pkl", "rb") as f:
        space = pickle.load(f)["space"]  # built by v6_sampler.py build on our own machine
    prs = pairs(space)
    if gauge == "l1":
        # start from a scrambled gauge so the fix cannot lean on PySCF's orientation
        scr = rotate(space, rot(space.norb, prs, np.random.default_rng(99).uniform(0, np.pi, len(prs))))
        sp = rotate(scr, rot(space.norb, prs, l1_angles(scr, prs)))
    else:
        ang = np.zeros(len(prs)) if gauge == 0 else np.random.default_rng(int(gauge)).uniform(0, np.pi, len(prs))
        sp = rotate(space, rot(space.norb, prs, ang))
    out = {}
    pt = grow_snap(sp, hfsd_start(sp, K0), 240, Ledger(), "pt2", {80, 160, 240})
    out["pt2"] = {B: (pt[B][0] - space.e_fci) * 1000 for B in (80, 160, 240)}
    led = Ledger()
    ref = grow_snap(sp, hfsd_start(sp, K0), 80, led, "hb", {80})[80]
    occ, V = np.linalg.eigh(rdm1(sp, ref[1], ref[2]))
    order = np.argsort(-occ)
    no = rotate(sp, V[:, order])
    sn = grow_snap(no, hfsd_start(no, K0, eps=-occ[order]), 240, led, "hb", {80, 160, 240})
    out["no"] = {B: (keep_top(no, *sn[B][:3], ledger=Ledger())[0] - space.e_fci) * 1000 for B in (80, 160, 240)}
    return dict(r=r, gauge=gauge, pairs=prs, m=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gauges", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    bonds = sorted(float(p.stem.split("_")[1]) for p in Path(a.data_dir).glob("N2_*.pkl"))
    jobs = [(a.data_dir, r, g) for r in bonds for g in list(range(a.gauges)) + ["l1"]]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for x in ex.map(job, jobs):
            res.append(x)
            Path(a.out).write_text(json.dumps(res))
    for r in bonds:
        for m in ("pt2", "no"):
            for B in (80, 160, 240):
                v = [x["m"][m][B] for x in res if x["r"] == r and x["gauge"] != "l1"]
                fix = [x["m"][m][B] for x in res if x["r"] == r and x["gauge"] == "l1"][0]
                print(f"GAUGE r={r} {m:3s} @{B}: mean {np.mean(v):.3f} min {min(v):.3f} max {max(v):.3f} "
                      f"std {np.std(v):.3f} | l1-fixed {fix:.3f} | pairs {res[0]['pairs']}")


if __name__ == "__main__":
    main()
