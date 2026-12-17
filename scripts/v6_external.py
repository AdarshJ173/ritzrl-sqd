"""Phase 6 external baselines at matched string budgets (PREREGISTRATION_V6.md).
  python scripts/v6_external.py --data-dir data/v6dev --out results/v6/raw/dev_external.json --draws 2000 2001 2002
qiskit-addon-sqd 0.15.0: diagonalize_fermionic_hamiltonian on the same noisy LUCJ samples (10,000 shots, 5%
bit flips), its own configuration recovery, symmetrize_spin=True, max_dim = B strings per spin, one batch.
PySCF selected CI (CIPSI-style, product alpha x beta string space) from HF: select_cutoff is lowered until the
string count passes B; the row is the first point at or above B, with its actual string count.
"""
from __future__ import annotations
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
BUDGETS = (80, 160, 240)


def to_bitmatrix(al, be, norb):
    x = (np.asarray(be, dtype=np.int64) << norb) | np.asarray(al, dtype=np.int64)
    n = 2 * norb
    return ((x[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(bool)


def qiskit_sqd(space, al, be, B, seed):
    from qiskit_addon_sqd.fermion import diagonalize_fermionic_hamiltonian
    t0 = time.perf_counter()
    bm = to_bitmatrix(al, be, space.norb)
    res = diagonalize_fermionic_hamiltonian(space.h1, space.h2, bm, samples_per_batch=len(bm), norb=space.norb,
                                            nelec=space.nelec, num_batches=1, max_iterations=10,
                                            symmetrize_spin=True, max_dim=B, seed=seed)
    sa, sb = res.sci_state.ci_strs_a, res.sci_state.ci_strs_b
    return dict(err=(res.energy + space.ecore - space.e_fci) * 1000, n_a=int(len(sa)), n_b=int(len(sb)),
                wall_sec=round(time.perf_counter() - t0, 3))


def pyscf_sci(space):
    from pyscf.fci import selected_ci
    rows = []
    for cut in (3e-3, 2e-3, 1.5e-3, 1e-3, 7e-4, 5e-4, 3.5e-4, 2.5e-4, 1.7e-4, 1.2e-4, 8e-5, 5e-5):
        t0 = time.perf_counter()
        s = selected_ci.SCI(); s.select_cutoff = cut; s.ci_coeff_cutoff = cut; s.conv_tol = 1e-9
        e, c = s.kernel(space.h1, space.h2, space.norb, space.nelec, ecore=space.ecore)
        na, nb = len(c._strs[0]), len(c._strs[1])
        rows.append(dict(cut=cut, err=(e - space.e_fci) * 1000, n_a=na, n_b=nb, wall_sec=round(time.perf_counter() - t0, 3)))
        if min(na, nb) >= max(BUDGETS):
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir"); ap.add_argument("--out"); ap.add_argument("--draws", type=int, nargs="*")
    ap.add_argument("--bond", type=float, default=None)
    a = ap.parse_args()
    from v6_sampler import sample
    out = []
    for p in sorted(Path(a.data_dir).glob("N2_*.pkl" if a.bond is None else f"N2_{a.bond:.3f}.pkl")):
        with open(p, "rb") as f:
            d = pickle.load(f)  # built by v6_sampler.py on our own machine
        sp = d["space"]
        rec = dict(r=sp.r, e_fci=sp.e_fci, pyscf_sci=pyscf_sci(sp), qiskit_sqd={})
        for draw in a.draws:
            al, be = sample(d["states"]["lucj"], sp, draw, 0.05, 0.05)
            rec["qiskit_sqd"][draw] = {B: qiskit_sqd(sp, al, be, B, draw) for B in BUDGETS}
        out.append(rec)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out))
        q = {B: np.mean([rec["qiskit_sqd"][dd][B]["err"] for dd in a.draws]) for B in BUDGETS}
        print(sp.r, "qiskit-sqd", {B: round(v, 2) for B, v in q.items()},
              "pyscf-sci", [(x["n_a"], round(x["err"], 2)) for x in rec["pyscf_sci"]], flush=True)


if __name__ == "__main__":
    main()
