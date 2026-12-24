"""Phase 8: how much do SQD and selected-CI errors depend on the orientation of degenerate orbitals?

Canonical orbitals of a linear molecule are not unique: each degenerate pi pair can be turned by any angle with no
change in orbital energies, Hartree-Fock energy or FCI energy. The string subspace, and so every method's error, can
change. Every arm uses the same molecule, basis, shots, noise and string budgets; only the orientation differs.

Orientations ("gauge" column)
  scf         what PySCF returns with the molecule on the z axis and symmetry off (Phases 1 to 5)
  axis:<v>    what PySCF returns when the same molecule lies along another direction in the input file
  rand:<s>    each pair of the scf orbitals turned by a uniform random angle, seed s
  l1          deterministic classical fix: the pair angles that minimise sum |(pq|rs)| (scripts/v7_fixgauge.py)
Methods at 80/160/240 strings
  sqd         plain SQD on the noisy LUCJ samples (ours)
  qiskit      qiskit-addon-sqd on the same samples, max_dim = strings
  pt2, no     PT2 growth, and NO+HB+ASCI, from the noisy LUCJ samples
  pt2c, noc   the same two from the classical HF+S+D start (no samples)
The circuit state is one physical state per geometry, rotated with the orbitals, so the circuit is held fixed.
  python scripts/v8_gauge.py build --out-dir data/v8dev --geoms N2:1.10 CO:1.128
  python scripts/v8_gauge.py run --data-dir data/v8dev --out results/v8/dev.json --rand 0 1 2 3 --draws 0 1 --workers 32
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
BUDGETS = (80, 160, 240)
AXES = {"x": (1, 0, 0), "111": (1, 1, 1), "123": (1, 2, 3)}
P_FLIP = 0.05


def register():
    """Molecules used here and not in ritzrl.chem. HF and CO match scripts/v5_confirm.py."""
    from ritzrl.chem import MOLECULES
    MOLECULES.setdefault("CO", (lambda r: f"C 0 0 0; O 0 0 {r}", "cc-pvdz", 10, 12))
    MOLECULES.setdefault("C2H2", (lambda r: f"H 0 0 -1.063; C 0 0 0; C 0 0 {r}; H 0 0 {r + 1.063}", "6-31g", 10, 12))
    return MOLECULES


def rotation_to(v):
    """Proper rotation taking z to v (Rodrigues)."""
    v = np.asarray(v, float) / np.linalg.norm(v)
    c = v[2]
    k = np.array([[0, 0, v[0]], [0, 0, v[1]], [-v[0], -v[1], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def turned(atoms, R):
    out = []
    for a in atoms.split(";"):
        name, *xyz = a.split()
        out.append(name + " " + " ".join(f"{x:.12f}" for x in R @ np.array(xyz, float)))
    return "; ".join(out)


def check_window(mol_name, r):
    """The active window must not cut a degenerate pair, or the FCI energy itself would depend on the orientation."""
    from pyscf import gto, scf
    geo, basis, ne, norb = register()[mol_name]
    mol = gto.M(atom=geo(r), basis=basis, unit="Angstrom", verbose=0)
    mf = scf.RHF(mol).run()
    e, nc = mf.mo_energy, (mol.nelectron - ne) // 2
    lo = e[nc] - e[nc - 1] if nc else np.inf
    hi = e[nc + norb] - e[nc + norb - 1] if nc + norb < len(e) else np.inf
    return float(min(lo, hi))


def build_one(args):
    out_dir, name, r = args
    from ritzrl.chem import build as build_space
    from ritzrl.sqd import lucj_state
    from v6_sampler import energy, robust_fci
    from v7_gauge import pairs
    mols = register()
    margin = check_window(name, r)
    if margin < 1e-3:
        return f"DROPPED {name} {r}: active window cuts a degenerate pair (gap {margin:.1e} Eh)"
    geo, basis, ne, norb = mols[name]
    sp = build_space(name, r)
    build_fci = sp.e_fci
    sp.e_fci, _, s2 = robust_fci(sp)
    state = lucj_state(sp)
    axes = {}
    for label, v in AXES.items():
        R = rotation_to(v)
        mols[f"{name}@{label}"] = (lambda d, R=R: turned(geo(d), R), basis, ne, norb)
        ax = build_space(f"{name}@{label}", r)
        # one-root FCI can stall above the ground state, so only the Hartree-Fock energy is required to agree
        if abs(ax.e_hf - sp.e_hf) > 1e-7:
            raise RuntimeError(f"{name} {r} axis {label}: Hartree-Fock energy differs by {ax.e_hf - sp.e_hf:.2e}")
        ax.e_fci = sp.e_fci
        st = lucj_state(ax)
        axes[label] = (ax, st, energy(ax, st))
    path = Path(out_dir) / f"{name}_{r:.3f}.pkl"
    with open(path, "wb") as f:
        pickle.dump({"space": sp, "state": state, "axes": axes, "pairs": pairs(sp)}, f)
    return (f"built {name} {r} E_FCI {sp.e_fci:.10f} (one root {1000 * (build_fci - sp.e_fci):+.4f} mHa) <S2> {s2:.1e} "
            f"pairs {pairs(sp)} LUCJ energy on z {energy(sp, state) + sp.ecore:.8f} "
            f"other axes {[round(x[2] + x[0].ecore, 8) for x in axes.values()]}")


def orient(d, gauge):
    """(space, circuit state) in the requested orientation, plus the pair angles used in degrees."""
    from v5_natorb import rotate
    from v6_sampler import rotate_state
    from v7_fixgauge import best_angles
    from v7_gauge import rot
    sp, state, prs = d["space"], d["state"], d["pairs"]
    if gauge == "scf" or not prs and not gauge.startswith("axis"):
        return sp, state, [0.0] * len(prs)
    if gauge.startswith("axis:"):
        ax, st, _ = d["axes"][gauge[5:]]
        return ax, st, None
    ang = best_angles(sp, prs) if gauge == "l1" else np.random.default_rng(int(gauge[5:])).uniform(0, np.pi, len(prs))
    U = rot(sp.norb, prs, ang)
    new = rotate(sp, U)
    return new, rotate_state(sp, new, state, U), [round(float(np.degrees(a)), 3) for a in ang]


def natural_path(sp, state, strs0, draw):
    """Phase 5 pipeline: HB growth to 80, natural orbitals, a fresh draw (or HF+S+D when state is None), HB, ASCI."""
    from ritzrl.v4.refinement import Ledger, keep_top
    from ritzrl.methods import K0
    from v5_confirm import hfsd_start
    from v5_natorb import rdm1, rotate
    from v6_sampler import grow_snap, rotate_state, start_strings
    led = Ledger()
    ref = grow_snap(sp, strs0, 80, led, "hb", {80})[80]
    occ, V = np.linalg.eigh(rdm1(sp, ref[1], ref[2]))
    order = np.argsort(-occ)
    U = V[:, order]
    no = rotate(sp, U)
    if state is None:
        strs = hfsd_start(no, K0, eps=-occ[order])
    else:
        strs = start_strings("lucj", no, {"lucj": rotate_state(sp, no, state, U)}, 10_000 + draw, K0)
    sn = grow_snap(no, strs, max(BUDGETS), led, "hb", set(BUDGETS))
    return {B: (keep_top(no, *sn[B][:3], ledger=Ledger())[0] - sp.e_fci) * 1000 for B in BUDGETS}


def job(args):
    path, gauge, draw, classical = args
    from ritzrl.methods import K0
    from ritzrl.sqd import sqd
    from ritzrl.v4.refinement import Ledger
    from v5_confirm import hfsd_start
    from v6_external import qiskit_sqd
    from v6_sampler import grow_snap, sample
    T0 = time.time()
    with open(path, "rb") as f:
        d = pickle.load(f)  # built by this script's build step on our own machine
    sp, state, angles = orient(d, gauge)
    name, r = Path(path).stem.rsplit("_", 1)
    m = {}
    if classical:
        s0 = hfsd_start(sp, K0)
        sn = grow_snap(sp, s0, max(BUDGETS), Ledger(), "pt2", set(BUDGETS))
        m["pt2c"] = {B: (sn[B][0] - sp.e_fci) * 1000 for B in BUDGETS}
        m["noc"] = natural_path(sp, None, s0, draw)
    al, be = sample(state, sp, draw, P_FLIP, P_FLIP)
    m["sqd"] = {B: (sqd(sp, al, be, B, seed=draw)[0] - sp.e_fci) * 1000 for B in BUDGETS}
    q = {B: qiskit_sqd(sp, al, be, B, draw) for B in BUDGETS}
    m["qiskit"] = {B: q[B]["err"] for B in BUDGETS}
    s0 = sqd(sp, al, be, K0, seed=draw)[1]
    sn = grow_snap(sp, s0, max(BUDGETS), Ledger(), "pt2", set(BUDGETS))
    m["pt2"] = {B: (sn[B][0] - sp.e_fci) * 1000 for B in BUDGETS}
    m["no"] = natural_path(sp, state, s0, draw)
    return dict(mol=name, r=float(r), gauge=gauge, draw=draw, pairs=d["pairs"], angles=angles,
                qiskit_strings={B: q[B]["n_a"] for B in BUDGETS}, m=m, sec=round(time.time() - T0, 1))


def run(a):
    paths = sorted(str(p) for p in Path(a.data_dir).glob("*.pkl"))
    gauges = ["scf", "l1"] + [f"axis:{k}" for k in AXES] + [f"rand:{s}" for s in a.rand]
    d0, rest = a.draws[0], a.draws[1:]
    jobs = [(p, g, d0, True) for p in paths for g in gauges]           # orientation varies, draw fixed
    jobs += [(p, g, d, False) for p in paths for g in ("scf", "l1") for d in rest]  # draw varies, orientation fixed
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            x = f.result()
            res.append(x)
            Path(a.out).write_text(json.dumps(res))
            print(f"{i}/{len(jobs)} {x['mol']} {x['r']} {x['gauge']:8s} d={x['draw']} @240 "
                  + " ".join(f"{k}={v[240]:.3f}" for k, v in x["m"].items()) + f" {x['sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--out-dir"); ap.add_argument("--data-dir"); ap.add_argument("--out")
    ap.add_argument("--geoms", nargs="*", help="MOL:distance, e.g. N2:1.10")
    ap.add_argument("--rand", type=int, nargs="*", default=[]); ap.add_argument("--draws", type=int, nargs="*", default=[0])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        return run(a)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    todo = [(a.out_dir, g.split(":")[0], float(g.split(":")[1])) for g in a.geoms]
    with ProcessPoolExecutor(a.workers) as ex:
        for line in ex.map(build_one, todo):
            print(line, flush=True)


if __name__ == "__main__":
    main()
