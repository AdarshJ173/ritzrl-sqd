"""Phase 7: iterated subspace natural orbitals, fully classical (no samples).

arm "seed:n:ref_k": seed basis = canonical (hf) or MP2 natural orbitals; then n times
{HF+S+D start, HB growth to ref_k, 1-RDM natural orbitals}; then HF+S+D start, HB growth to B, ASCI keep-top.
hf:1:80 is the Phase 6 hfsd no+hb+asci pipeline. All reference builds are charged.
  python scripts/v7_iterno.py --data-dir data/v7dev --out x.json --arms hf:1:80 hf:2:80 --workers 24
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
BUDGETS = (80, 160, 240)


def job(args):
    data_dir, r, arm = args
    from ritzrl.methods import K0
    from ritzrl.v4.refinement import Ledger, keep_top
    from v5_confirm import hfsd_start, refine, row
    from v5_natorb import rdm1, rotate
    from v6_sampler import grow_snap, spin_sq
    from v7_classical_no import natural_orbitals
    with open(Path(data_dir) / f"N2_{r:.3f}.pkl", "rb") as f:
        space = pickle.load(f)["space"]  # built by v6_sampler.py build on our own machine
    seed, n_iter, ref_k = arm.split(":")
    n_iter, ref_k = int(n_iter), int(ref_k)
    t0 = time.perf_counter()
    led = Ledger()
    sp, eps = space, None
    if seed == "mp2":
        U, occ, _, _ = natural_orbitals(space, "mp2no")
        sp, eps = rotate(space, U), -occ
    for _ in range(n_iter):
        ref = grow_snap(sp, hfsd_start(sp, K0, eps=eps), ref_k, led, "hb", {ref_k})[ref_k]
        occ, V = np.linalg.eigh(rdm1(sp, ref[1], ref[2]))
        order = np.argsort(-occ)
        sp, eps = rotate(sp, V[:, order]), -occ[order]
    pre = time.perf_counter() - t0
    sn = grow_snap(sp, hfsd_start(sp, K0, eps=eps), max(BUDGETS), led, "hb", set(BUDGETS))
    out = {}
    for B in BUDGETS:
        r0 = row(sp, sn[B])
        r0["wall_sec"] = round(r0["wall_sec"] + pre, 3)
        o = refine(sp, sn[B], "asci", r0)
        _, c, s, _ = keep_top(sp, *sn[B][:3], ledger=Ledger())
        o["s2"] = spin_sq(sp, c, s)
        out[B] = o
    return dict(r=r, arm=arm, spin_shift=float(os.environ.get("RITZRL_SPIN_SHIFT", "0")), m=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    bonds = sorted(float(p.stem.split("_")[1]) for p in Path(a.data_dir).glob("N2_*.pkl"))
    jobs = [(a.data_dir, r, arm) for r in bonds for arm in a.arms]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for x in ex.map(job, jobs):
            res.append(x)
            Path(a.out).write_text(json.dumps(res))
            v = x["m"][240]
            print(f"r={x['r']} {x['arm']:9s} @240 err={v['err']:.3f} lookups={v['lookups']} wall={v['wall_sec']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
