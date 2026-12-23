"""Phase 6 sampler-ceiling and spin-purity runs (PREREGISTRATION_V6.md).
  python scripts/v6_sampler.py build --out-dir data/v6dev --bonds 1.10 1.95 2.70
  python scripts/v6_sampler.py run --data-dir data/v6dev --out results/v6/raw/dev.json --draws 2000 2001 2002 --workers 4
For every start the same two pipelines run at 80/160/240 strings:
  pt2         PT2 growth from the start's SQD strings (K0 strings)
  no+hb+asci  HB growth to 80, 1-RDM natural orbitals, a fresh draw from the same kind of start in the rotated
              basis, SQD start, HB growth, ASCI keep-top (the Phase 5 pipeline, all stages charged)
Starts: lucj (noisy, ours), lucj0 (noiseless), lucj_asym (p10=0.08, p01=0.02), fci (noisy), fci0 (noiseless),
te1/te3 (e^{-iHt}|HF>, t=1 and 3 Eh^-1, noisy), uniform (uniform random bitstrings + recovery), hfsd (classical).
Each row also carries <S^2> of the final Ritz vector.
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

SHOTS = 10_000
BUDGETS = (80, 160, 240)
STARTS = ("lucj", "lucj0", "lucj_asym", "fci", "fci0", "te1", "te3", "uniform", "hfsd")
NOISE = {"lucj": (0.05, 0.05), "lucj0": (0, 0), "lucj_asym": (0.02, 0.08), "fci": (0.05, 0.05), "fci0": (0, 0),
         "te1": (0.05, 0.05), "te3": (0.05, 0.05)}  # (p 0->1, p 1->0)


def te_state(space, t, dt=0.25, m=20):
    """e^{-iHt}|HF> by short-time Lanczos propagation (m Krylov vectors per step of dt), H = active-space H."""
    from pyscf.fci import direct_spin1
    from scipy.linalg import eigh_tridiagonal
    h2e = direct_spin1.absorb_h1e(space.h1, space.h2, space.norb, space.nelec, 0.5)
    from pyscf.fci import cistring
    n = len(cistring.make_strings(range(space.norb), space.nelec[0]))

    def hv(x):
        x = x.reshape(n, n)
        return (direct_spin1.contract_2e(h2e, x.real, space.norb, space.nelec)
                + 1j * direct_spin1.contract_2e(h2e, x.imag, space.norb, space.nelec)).ravel()
    v = np.zeros(n * n, dtype=complex); v[0] = 1.0  # HF is address 0 in PySCF string order
    for _ in range(int(round(t / dt))):
        Q = np.zeros((m, n * n), dtype=complex); a = np.zeros(m); b = np.zeros(m - 1)
        Q[0] = v / np.linalg.norm(v); k = m
        for j in range(m):
            w = hv(Q[j]); a[j] = np.vdot(Q[j], w).real
            w = w - a[j] * Q[j] - (b[j - 1] * Q[j - 1] if j else 0)
            w = w - Q[:j + 1].T @ (Q[:j + 1].conj() @ w)
            if j < m - 1:
                b[j] = np.linalg.norm(w)
                if b[j] < 1e-12:
                    k = j + 1; break
                Q[j + 1] = w / b[j]
        ev, S = eigh_tridiagonal(a[:k], b[:k - 1])
        v = np.linalg.norm(v) * (Q[:k].T @ (S @ (np.exp(-1j * ev * dt) * S[0])))
    return v / np.linalg.norm(v)


def robust_fci(sp):
    """Phase 6 audit: one Davidson root can stall in a spin-mixed vector at stretched N2 (the Phase 5 3.20 A
    reference was 0.137 mHa too high). Solve 3 roots at conv_tol 1e-12 and keep the lowest, which must be a singlet."""
    from pyscf.fci import direct_spin1, spin_op
    # Phase 7 deviation (before any locked data): 3 roots can leave a spin-mixed lowest vector near a
    # singlet/triplet/quintet crossing (raised at 2.70 A on a second machine). Escalate; same accept rule.
    for nroots, space_, cycles in ((3, 12, 100), (6, 40, 500), (10, 60, 1000)):
        s = direct_spin1.FCI(); s.conv_tol = 1e-12; s.nroots = nroots; s.max_space = space_; s.max_cycle = cycles
        e, v = s.kernel(sp.h1, sp.h2, sp.norb, sp.nelec, ecore=sp.ecore)
        i = int(np.argmin(e)); s2 = float(spin_op.spin_square0(v[i], sp.norb, sp.nelec)[0])
        if s2 <= 1e-4:
            break
    if s2 > 1e-4:
        raise RuntimeError(f"lowest FCI root is not a singlet: <S^2>={s2}")
    return float(min(min(e), sp.e_fci)), np.asarray(v[i]).ravel(), s2


def build(out_dir, bonds):
    from ritzrl.chem import build as build_space
    from ritzrl.sqd import lucj_state
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for r in bonds:
        sp = build_space("N2", r, with_fci_vec=True)
        sp.e_fci, sp.fci_vec, s2_fci = robust_fci(sp)
        states = {"lucj": lucj_state(sp), "fci": np.asarray(sp.fci_vec).ravel(), "te1": te_state(sp, 1.0),
                  "te3": te_state(sp, 3.0)}
        sp.fci_vec = None
        with open(Path(out_dir) / f"N2_{r:.3f}.pkl", "wb") as f:
            pickle.dump({"space": sp, "states": states}, f)
        print("built", r, round(sp.e_fci, 8), flush=True)


def sample(vec, sp, seed, p01, p10, shots=SHOTS):
    import ffsim
    rng = np.random.default_rng(seed)
    raw = np.asarray(ffsim.sample_state_vector(vec, norb=sp.norb, nelec=sp.nelec, shots=shots,
                                               bitstring_type=ffsim.BitstringType.INT, seed=rng), dtype=np.int64)
    n = 2 * sp.norb
    bits = (raw[:, None] >> np.arange(n)) & 1
    u = rng.random(bits.shape)
    flip = np.where(bits == 1, u < p10, u < p01)
    raw = raw ^ (flip * (1 << np.arange(n))).sum(1).astype(np.int64)
    full = (1 << sp.norb) - 1
    return raw & full, raw >> sp.norb


def uniform(sp, seed, shots=SHOTS):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 1 << (2 * sp.norb), size=shots, dtype=np.int64)
    full = (1 << sp.norb) - 1
    return raw & full, raw >> sp.norb


def energy(sp, vec):
    from pyscf.fci import direct_spin1
    h2e = direct_spin1.absorb_h1e(sp.h1, sp.h2, sp.norb, sp.nelec, 0.5)
    n = int(round(np.sqrt(len(vec))))
    v = np.asarray(vec).reshape(n, n)
    e = 0.0  # <v|H|v> = <Re v|H|Re v> + <Im v|H|Im v> for a real symmetric H
    for part in (v.real, v.imag):
        if np.any(part):
            e += float(np.vdot(part, direct_spin1.contract_2e(h2e, part, sp.norb, sp.nelec)))
    return e


def rotate_state(space, sp_rot, vec, U):
    import ffsim
    e0 = energy(space, vec)
    for M in (U, U.T):
        v1 = np.asarray(ffsim.apply_orbital_rotation(vec, M, sp_rot.norb, sp_rot.nelec))
        if abs(energy(sp_rot, v1) - e0) < 1e-8:
            return v1
    raise RuntimeError("orbital rotation did not preserve the state energy")


def spin_sq(space, c, strs):
    from pyscf.fci import cistring, spin_op
    from ritzrl.sqd import all_strings
    n = len(all_strings(space.norb, space.nelec[0]))
    addr = cistring.strs2addr(space.norb, space.nelec[0], strs)
    C = np.zeros((n, n)); C[np.ix_(addr, addr)] = c
    return float(spin_op.spin_square0(C, space.norb, space.nelec)[0])


def draw_samples(kind, sp, states, seed):
    if kind == "uniform":
        return uniform(sp, seed)
    base = kind.rstrip("0").replace("_asym", "")
    p01, p10 = NOISE[kind]
    return sample(states[base], sp, seed, p01, p10)


def start_strings(kind, sp, states, seed, k):
    from ritzrl.sqd import sqd
    al, be = draw_samples(kind, sp, states, seed)
    return sqd(sp, al, be, k, seed=seed)[1]


def plain(kind, space, states, draw):
    """Sampler-only quality: plain SQD with B strings from the start's samples (no growth); for hfsd the
    B lowest-gap HF+S+D strings."""
    from ritzrl.sqd import sqd, subspace_energy
    from v5_confirm import hfsd_start
    out = {}
    if kind != "hfsd":
        al, be = draw_samples(kind, space, states, draw)
    for B in BUDGETS:
        e = subspace_energy(space, hfsd_start(space, B))[0] if kind == "hfsd" else sqd(space, al, be, B, seed=draw)[0]
        out[B] = dict(err=(e - space.e_fci) * 1000)
    return out


def grow_snap(space, strs, kmax, led, sel, snaps):
    """As v5_confirm.grow_snap, but each round adds min(10, next snapshot - size) strings, so a start with fewer
    than K0 distinct strings (noiseless samplers) still lands on every snapshot size."""
    from ritzrl.heatbath import hb_candidates
    from ritzrl.pt2 import string_scores
    from ritzrl.v4.refinement import solve
    from v5_confirm import cost, PER
    t0 = time.perf_counter()
    e, c, strs = solve(space, strs, ledger=led)
    out = {}
    while True:
        if len(strs) in snaps:
            out[len(strs)] = (e, c, strs, cost(led, t0))
        if len(strs) >= kmax:
            return out
        step = min(PER, min(b for b in snaps if b > len(strs)) - len(strs))
        if sel == "pt2":
            pool, sc, _ = string_scores(space, e, c, strs)
            led.lookups += (len(pool) + len(strs)) ** 2
        else:
            pool, sc, _, cst = hb_candidates(space, c, strs, k=8)
            led.lookups += cst["lookups"]
        e, c, strs = solve(space, np.concatenate([strs, pool[np.argsort(-sc)[:step]]]), prev=(strs, c), ledger=led)


def job(args):
    data_dir, r, draw, kind = args
    from ritzrl.methods import K0
    from ritzrl.v4.refinement import Ledger, keep_top
    from v5_confirm import hfsd_start, refine, row
    from v5_natorb import rdm1, rotate
    with open(Path(data_dir) / f"N2_{r:.3f}.pkl", "rb") as f:
        d = pickle.load(f)  # built by this script's build step on our own machine
    space, states = d["space"], d["states"]
    T0 = time.time()
    strs0 = hfsd_start(space, K0) if kind == "hfsd" else start_strings(kind, space, states, draw, K0)
    m = {"sqd": plain(kind, space, states, draw)}
    n0 = int(len(strs0))
    snaps = grow_snap(space, strs0, max(BUDGETS), Ledger(), "pt2", set(BUDGETS))
    m["pt2"] = {B: dict(row(space, snaps[B]), s2=spin_sq(space, snaps[B][1], snaps[B][2])) for B in BUDGETS}
    led = Ledger(); t0 = time.perf_counter()
    ref = grow_snap(space, strs0, 80, led, "hb", {80})[80]
    occ, V = np.linalg.eigh(rdm1(space, ref[1], ref[2]))
    U = V[:, np.argsort(-occ)]; occ = np.sort(occ)[::-1]
    sp = rotate(space, U)
    if kind == "hfsd":
        strs1 = hfsd_start(sp, K0, eps=-occ)
    elif kind == "uniform":
        strs1 = start_strings("uniform", sp, None, 10_000 + draw, K0)
    else:
        base = kind.rstrip("0").replace("_asym", "")
        rot = {base: rotate_state(space, sp, states[base], U)}
        strs1 = start_strings(kind, sp, rot, 10_000 + draw, K0)
    pre = time.perf_counter() - t0
    sn = grow_snap(sp, strs1, max(BUDGETS), led, "hb", set(BUDGETS))
    m["no+hb+asci"] = {}
    for B in BUDGETS:
        r0 = row(sp, sn[B]); r0["wall_sec"] = round(r0["wall_sec"] + pre, 3)
        out = refine(sp, sn[B], "asci", r0)
        e_, c_, s_, _ = keep_top(sp, *sn[B][:3], ledger=Ledger())  # same deterministic call as refine, for <S^2>
        out["s2"] = spin_sq(sp, c_, s_)
        m["no+hb+asci"][B] = out
    return dict(r=r, draw=draw, start=kind, n0=n0, spin_shift=float(os.environ.get("RITZRL_SPIN_SHIFT", "0")), e_fci=space.e_fci, m=m, sec=round(time.time() - T0, 1))


def plain_job(args):
    data_dir, r, draw, kind = args
    with open(Path(data_dir) / f"N2_{r:.3f}.pkl", "rb") as f:
        d = pickle.load(f)  # built by this script's build step on our own machine
    return dict(r=r, draw=draw, start=kind, m={"sqd": plain(kind, d["space"], d["states"], draw)})


def run(data_dir, out, draws, workers, starts):
    bonds = sorted(float(p.stem.split("_")[1]) for p in Path(data_dir).glob("N2_*.pkl"))
    jobs = [(data_dir, r, d, s) for r in bonds for d in draws for s in starts]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for i, x in enumerate(ex.map(job, jobs), 1):
            res.append(x)
            Path(out).write_text(json.dumps(res))
            print(f"{i}/{len(jobs)} r={x['r']} d={x['draw']} {x['start']:9s} @240 pt2={x['m']['pt2'][240]['err']:.2f} "
                  f"no+hb+asci={x['m']['no+hb+asci'][240]['err']:.2f} s2={x['m']['pt2'][240]['s2']:.4f} {x['sec']}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--out-dir"); ap.add_argument("--data-dir"); ap.add_argument("--out")
    ap.add_argument("--bonds", type=float, nargs="*"); ap.add_argument("--draws", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--starts", nargs="*", default=list(STARTS))
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out_dir, a.bonds)
    else:
        run(a.data_dir, a.out, a.draws, a.workers, a.starts)


if __name__ == "__main__":
    main()
