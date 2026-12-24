"""Recheck the N2 full CI references in 16 orbitals (19 million determinants) on a GPU.

scripts/audit_references.py does this with PySCF on the CPU and needs far longer than a short rental. This is a separate solver:
a block Davidson for the lowest states with C symmetric (even total spin, so singlets), started from the lowest determinants plus
a little noise so that no symmetry is left out: three states in single precision, then the lowest in double precision to a residual of 1e-5. --check first repeats N2 geometries in 12 orbitals whose references
were already rechecked with PySCF. A last solve with C antisymmetric (odd total spin) shows whether a triplet lies lower.
Each geometry is written as soon as it is done.
python scripts/audit_n2_16_gpu.py --out results/audit/references_n2_16_gpu.json --check 1.15 3.0"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, torch
from pyscf import ao2mo, gto, mcscf, scf
from pyscf.fci import spin_op
from ritzrl.chem import MOLECULES
from ritzrl.gpu import engine as E

DT = torch.float64


def integrals(name, r):  # the same steps as ritzrl.chem.build, without its full CI
    geo, basis, ne, norb = MOLECULES[name]; mol = gto.M(atom=geo(r), basis=basis, unit="Angstrom", verbose=0, symmetry=False); mf = scf.RHF(mol).run()
    if not mf.converged:
        mf = scf.newton(mf).run()
    cas = mcscf.CASCI(mf, norb, ne); h1, ecore = cas.get_h1eff(); c = cas.ncore + norb
    return h1, ao2mo.restore(1, cas.get_h2eff(), norb), ne // 2, float(ecore), float(mf.mo_energy[c] - mf.mo_energy[c - 1])


class Full:
    def __init__(self, H, chunk=256):
        self.H, T = H, H.T; self.Hs, self.V, self.hd = H.pieces(); self.chunk = chunk; N = T.N; self.N = N
        # neighbours of every string under E_m = E_pq + E_qp: string, pair index, sign (or occupation on the diagonal)
        o = torch.argsort(T.sx, stable=True); L = len(o) // N; y = T.sy[o].reshape(N, L); a = torch.arange(N, device=T.dev)[:, None]
        self.Hs2, self.V2 = self.Hs, self.V; occ = torch.where(T.occ > 0)[1].reshape(N, T.nel)
        self.y = torch.cat([y, a.expand(N, T.nel)], 1); self.m = torch.cat([T.mtab[a, y].long(), T.m_diag[occ]], 1); self.s = self.s2 = torch.cat([T.stab[a, y].to(DT), torch.ones(N, T.nel, dtype=DT, device=T.dev)], 1)

    def to(self, typ):
        self.Hs, self.V, self.s = self.Hs2.to(typ), self.V2.to(typ), self.s2.to(typ)

    def __call__(self, C, sign):
        A = self.Hs @ C; out = A + sign * A.T; N, M = self.N, self.H.T.M
        for i in range(0, N, self.chunk):
            j = slice(i, i + self.chunk); n = len(self.y[j]); W = torch.zeros(M, n, N, dtype=C.dtype, device=C.device)
            W[self.m[j], torch.arange(n, device=C.device)[:, None]] = self.s[j][:, :, None] * C[self.y[j]]
            W = (self.V @ W.reshape(M, -1)).reshape(M, n, N).transpose(1, 2)
            for b in range(0, N, 1456):
                b = slice(b, b + 1456); out[j, b] += (self.s[b][:, :, None] * W[self.m[b], self.y[b]]).sum(1).T
        return out


def davidson(F, sign, roots=3, extra=3, maxit=80, tol=1e-5, space=24):
    """Lowest `roots` states in single precision, then the lowest one polished in double precision with the others kept in the space."""
    N, d = F.N, F.hd; iu = torch.triu_indices(N, N, 0 if sign > 0 else 1, device=d.device); low = torch.argsort(d[iu[0], iu[1]])[:roots + extra]; g = torch.Generator(d.device).manual_seed(0)
    sym = lambda X: 0.5 * (X + sign * X.T)  # noqa: E731
    new = []
    for k in low:
        X = 1e-3 * torch.randn(N, N, dtype=DT, device=d.device, generator=g) / (1 + (d - d.min())) ** 2; X[iu[0, k], iu[1, k]] += 1; new.append(sym(X).ravel())
    del iu; n_sigma = its = 0
    for typ, stop, want in ((torch.float32, 3e-4, roots), (DT, tol, 1)):
        F.to(typ); dd = d.to(typ); B = torch.zeros(space + roots, N * N, dtype=typ, device=d.device); S = torch.zeros_like(B); n = 0; torch.cuda.empty_cache()  # fixed storage: growing it fragments the memory
        for _ in range(maxit):
            for t in new:
                t = t.to(typ)
                for _ in range(2):
                    t = t - B[:n].T @ (B[:n] @ t)
                if float(t.norm()) > 1e-9:
                    B[n] = t / t.norm(); S[n] = F(B[n].reshape(N, N), sign).ravel(); n += 1; n_sigma += 1
            its += 1; P = (B[:n] @ S[:n].T).double(); w, u = torch.linalg.eigh(0.5 * (P + P.T)); u = u.to(typ); k = min(roots, n)
            X = u[:, :k].T @ B[:n]; R = u[:, :k].T @ S[:n] - w[:k, None].to(typ) * X; rn = R.norm(dim=1)
            if float(rn[0]) < stop and float(rn[:want].max()) < 1e-3:
                break
            new = [sym((r / torch.where((dd - float(e)).abs() < 1e-2, torch.full_like(dd, 1e-2), dd - float(e)).ravel()).reshape(N, N)).ravel() for r, e, q in zip(R[:want], w, rn) if float(q) > stop]
            if n + len(new) > space:
                m = min(2 * roots, n); a, b = u[:, :m].T @ B[:n], u[:, :m].T @ S[:n]; B[:m], S[:m] = a, b; n = m; del a, b
        new = [x.clone() for x in X]
    return w[:k].tolist(), X[0].reshape(N, N), rn.tolist(), its, n_sigma


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--check", type=float, nargs="*", default=[]); a = ap.parse_args(); rows = []
    known = {(x["mol"], x["r"]): x["robust"] for x in json.load(open("results/audit/references.json")) if "robust" in x}
    stored = {r["r"]: r["e_fci"] for r in json.load(open("results/a3_n2_16.json"))["refs"]}
    for name, r, sign in [("N2", r, 1) for r in a.check] + [("N2_16", r, 1) for r in stored] + [("N2_16", r, -1) for r in stored]:
        t = time.time(); h1, h2, nel, ecore, gap = integrals(name, r); F = Full(E.Ham(h1, h2, nel, "cuda", ecore)); w, C, rn, it, ns = davidson(F, sign, *((3, 3) if sign > 0 else (1, 2)))
        e = w[0] + ecore; row = dict(mol=name, r=r, sector="even spin" if sign > 0 else "odd spin", e=e, higher=[x + ecore for x in w[1:]], residual=rn[0], iterations=it, solves=ns, gap_above_window=gap)
        if sign > 0:
            row["s2"] = float(spin_op.spin_square0(C.cpu().numpy(), F.H.T.norb, (nel, nel))[0]); ref = stored[r] if name == "N2_16" else known[name, r]
            row["reference_minus_this_mha"] = (ref - e) * 1000
        row["seconds"] = round(time.time() - t, 1); rows.append(row); Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rows, indent=1)); print(json.dumps(row), flush=True)
        del F, C; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
