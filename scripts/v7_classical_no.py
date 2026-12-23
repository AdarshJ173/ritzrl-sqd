"""Phase 7 control (PREREGISTRATION_V7.md): are sample-derived natural orbitals better than free classical ones?

Orbital source: MP2 or CCSD unrelaxed 1-RDM of the active space (no samples, no reference subspace).
Start in that basis: hfsd (no quantum) or lucj (one circuit run, 10,000 noisy shots).
Selector: identical to Phase 6 no+hb+asci (HB growth from K0 strings, then ASCI keep-top).
  python scripts/v7_classical_no.py --data-dir data/v6c --out x.json --draws 3000 3001 --workers 20
RITZRL_SPIN_SHIFT=0.5 gives the singlet-targeted run, as in Phase 6.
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
ARMS = ("mp2no:hfsd", "ccsdno:hfsd", "mp2no:lucj", "ccsdno:lucj")


def active_mf(space):
    """RHF object for the active-space Hamiltonian itself (orbitals = the canonical active orbitals)."""
    from pyscf import ao2mo, gto, scf
    n = space.norb
    mol = gto.M(verbose=0)
    mol.nelectron = sum(space.nelec)
    mol.incore_anyway = True
    mf = scf.RHF(mol)
    mf.get_hcore = lambda *a: space.h1
    mf.get_ovlp = lambda *a: np.eye(n)
    mf._eri = ao2mo.restore(8, space.h2, n)
    mf.mo_coeff = np.eye(n)
    mf.mo_occ = np.where(np.arange(n) < space.nelec[0], 2.0, 0.0)
    fock = mf.get_fock(dm=mf.make_rdm1())
    off = np.abs(fock - np.diag(np.diag(fock))).max()
    if off > 1e-3:  # canonical only to SCF tolerance (5e-5 seen at 2.70 A)
        raise RuntimeError(f"active orbitals are not canonical: max off-diagonal Fock {off:.2e}")
    mf.mo_energy = np.diag(fock).copy()
    return mf


def natural_orbitals(space, how):
    """(U, occupations, converged, seconds). U columns sorted by descending occupation."""
    from pyscf import cc, mp
    t0 = time.perf_counter()
    mf = active_mf(space)
    converged = True
    if how == "mp2no":
        m = mp.MP2(mf)
        m.kernel()
        dm = m.make_rdm1()
    else:
        m = cc.CCSD(mf)
        m.max_cycle = 200
        m.kernel()
        m.solve_lambda()
        converged = bool(m.converged and m.converged_lambda)
        dm = m.make_rdm1()
    dm = 0.5 * (dm + dm.T)
    if not np.all(np.isfinite(dm)):
        raise RuntimeError(f"{how} density matrix is not finite")
    occ, V = np.linalg.eigh(dm)
    order = np.argsort(-occ)
    return V[:, order], occ[order], converged, time.perf_counter() - t0


def job(args):
    data_dir, r, draw, arm = args
    from ritzrl.methods import K0
    from ritzrl.v4.refinement import Ledger, keep_top
    from v5_confirm import hfsd_start, refine, row
    from v5_natorb import rotate
    from v6_sampler import grow_snap, rotate_state, spin_sq, start_strings
    with open(Path(data_dir) / f"N2_{r:.3f}.pkl", "rb") as f:
        d = pickle.load(f)  # built by v6_sampler.py build on our own machine
    space, states = d["space"], d["states"]
    how, start = arm.split(":")
    T0 = time.time()
    t0 = time.perf_counter()
    U, occ, converged, _ = natural_orbitals(space, how)
    sp = rotate(space, U)
    if start == "hfsd":
        strs = hfsd_start(sp, K0, eps=-occ)
    else:
        strs = start_strings("lucj", sp, {"lucj": rotate_state(space, sp, states["lucj"], U)}, 10_000 + draw, K0)
    pre = time.perf_counter() - t0
    sn = grow_snap(sp, strs, max(BUDGETS), Ledger(), "hb", set(BUDGETS))
    out = {}
    for B in BUDGETS:
        r0 = row(sp, sn[B])
        r0["wall_sec"] = round(r0["wall_sec"] + pre, 3)
        o = refine(sp, sn[B], "asci", r0)
        _, c, s, _ = keep_top(sp, *sn[B][:3], ledger=Ledger())
        o["s2"] = spin_sq(sp, c, s)
        out[B] = o
    return dict(r=r, draw=draw, arm=arm, converged=converged, occ=[round(float(x), 5) for x in occ],
                spin_shift=float(os.environ.get("RITZRL_SPIN_SHIFT", "0")), m=out, sec=round(time.time() - T0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    bonds = sorted(float(p.stem.split("_")[1]) for p in Path(a.data_dir).glob("N2_*.pkl"))
    jobs = [(a.data_dir, r, d, arm) for r in bonds for arm in ARMS for d in a.draws
            if arm.endswith("lucj") or d == a.draws[0]]  # hfsd arms are deterministic
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, x in enumerate(ex.map(job, jobs), 1):
            res.append(x)
            Path(a.out).write_text(json.dumps(res))
            print(f"{i}/{len(jobs)} r={x['r']} d={x['draw']} {x['arm']:12s} @240 {x['m'][240]['err']:.3f} "
                  f"conv={x['converged']} {x['sec']}s", flush=True)


if __name__ == "__main__":
    main()
