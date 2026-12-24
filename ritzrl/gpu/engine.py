"""GPU string-space engine: product-space Ritz solves, PT2 / ASCI / heat-bath growth and orbital gradients.

Everything that depends only on (norb, nelec per spin) is tabulated once, so changing the molecule or rotating the
orbitals costs a table lookup. A subspace of K strings means K x K determinants, the same convention as ritzrl.sqd.
H = same-spin part (string matrix Hs) on each side + sum_mn V_mn E_m C E_n, m and n running over orbital pairs p <= q
with E_m = E_pq + E_qp (E_pp on the diagonal).
"""
from __future__ import annotations

import itertools
import weakref

import numpy as np
import torch

DT = torch.float64


class Tables:
    _cache = {}

    @classmethod
    def get(cls, norb, nel, dev):
        k = (norb, nel, str(dev))
        if k not in cls._cache:
            cls._cache[k] = cls(norb, nel, dev)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()  # the build needs far more than the tables keep
        return cls._cache[k]

    def __init__(self, norb, nel, dev):
        self.norb, self.nel, self.dev = norb, nel, dev
        s = np.array(sorted(sum(1 << i for i in c) for c in itertools.combinations(range(norb), nel)), dtype=np.int64)
        self.strs = s
        self.N = N = len(s)
        bits_np = ((s[:, None] >> np.arange(norb)) & 1).astype(np.int8)
        bits = torch.tensor(bits_np, device=dev)
        self.occ = bits.to(DT)
        st = torch.tensor(s, device=dev)
        nd = nel - (self.occ.float() @ self.occ.float().T).round().to(torch.int64)
        cum = torch.cat([torch.zeros(N, 1, device=dev, dtype=torch.int64), bits.to(torch.int64).cumsum(1)], 1)
        # number of occupied orbitals of string i strictly between p and q
        def between(i, p, q):
            lo, hi = torch.minimum(p, q), torch.maximum(p, q)
            return cum[i, hi] - cum[i, lo + 1]
        order = torch.arange(1, norb + 1, device=dev)
        lowest = lambda b: (b * (norb + 1 - order)).argmax(1)  # noqa: E731
        highest = lambda b: (b * order).argmax(1)  # noqa: E731
        # singles: <x| a+_p a_q |y>
        x, y = torch.where(nd == 1)
        p = lowest((bits[x] & ~bits[y] & 1).to(torch.int64)); q = lowest((bits[y] & ~bits[x] & 1).to(torch.int64))
        self.sx, self.sy, self.sp, self.sq = x, y, p, q
        self.ss = (1 - 2 * (between(y, p, q) % 2)).to(DT)
        # doubles, pairing p1<-q1 then p2<-q2
        x, y = torch.where(nd == 2)
        bx = (bits[x] & ~bits[y] & 1).to(torch.int64); by = (bits[y] & ~bits[x] & 1).to(torch.int64)
        p1, p2, q1, q2 = lowest(bx), highest(bx), lowest(by), highest(by)
        z = torch.searchsorted(st, st[y] - (1 << q1) + (1 << p1))
        self.dx, self.dy, self.dp1, self.dp2, self.dq1, self.dq2 = x, y, p1, p2, q1, q2
        self.ds = (1 - 2 * ((between(y, p1, q1) + between(z, p2, q2)) % 2)).to(DT)
        iu = torch.triu_indices(norb, norb, device=dev)
        self.pp, self.pq = iu[0], iu[1]
        self.M = len(self.pp)
        m_of = torch.zeros(norb, norb, dtype=torch.int64, device=dev)
        m_of[iu[0], iu[1]] = torch.arange(self.M, device=dev); m_of[iu[1], iu[0]] = torch.arange(self.M, device=dev)
        self.m_diag = m_of.diagonal()
        self.mtab = torch.zeros(N, N, dtype=torch.int16, device=dev)
        self.stab = torch.zeros(N, N, dtype=torch.int8, device=dev)
        self.mtab[self.sx, self.sy] = m_of[self.sp, self.sq].to(torch.int16)
        self.stab[self.sx, self.sy] = self.ss.to(torch.int8)

    def idx(self, strs):
        return torch.tensor(np.searchsorted(self.strs, np.sort(np.asarray(strs, dtype=np.int64))), device=self.dev)


class Ham:
    """Hamiltonian of one molecule in one orbital basis (h1, h2 torch tensors, h2 in chemist notation)."""

    _big = []

    def __init__(self, h1, h2, nel, dev="cuda", ecore=0.0, x=None):
        self.h1 = torch.as_tensor(h1, dtype=DT, device=dev); self.h2 = torch.as_tensor(h2, dtype=DT, device=dev)
        self.T = Tables.get(self.h1.shape[0], nel, dev)
        self.ecore, self.nel, self.dev = float(ecore), nel, dev
        self.x = None if x is None else torch.as_tensor(x, dtype=DT, device=dev)  # dipole matrices (3, p, q), optional
        self._full = None

    def rotated(self, U):
        h1 = U.T @ self.h1 @ U
        h2 = torch.einsum("pqrs,pi->iqrs", self.h2, U); h2 = torch.einsum("iqrs,qj->ijrs", h2, U)
        h2 = torch.einsum("ijrs,rk->ijks", h2, U); h2 = torch.einsum("ijks,sl->ijkl", h2, U)
        return Ham(h1, h2, self.nel, self.dev, self.ecore, None if self.x is None else U.T @ self.x @ U)

    def pieces(self):
        """(Hs full string matrix, V pair matrix, J diag for hdiag)."""
        if self._full is None:
            T, h1, h2 = self.T, self.h1, self.h2
            J = torch.einsum("iijj->ij", h2); K = torch.einsum("ijji->ij", h2)
            Hs = torch.zeros(T.N, T.N, dtype=DT, device=self.dev)
            G = h2.diagonal(dim1=2, dim2=3) - torch.einsum("pkkq->pqk", h2)  # (pq|kk) - (pk|kq)
            Hs[T.sx, T.sy] = T.ss * (h1[T.sp, T.sq] + (G[T.sp, T.sq] * T.occ[T.sy]).sum(1))
            Hs[T.dx, T.dy] = T.ds * (h2[T.dp1, T.dq1, T.dp2, T.dq2] - h2[T.dp1, T.dq2, T.dp2, T.dq1])
            d = T.occ @ h1.diagonal() + 0.5 * ((T.occ @ (J - K)) * T.occ).sum(1)
            ii = torch.arange(T.N, device=self.dev); Hs[ii, ii] = d
            V = h2[T.pp, T.pq][:, T.pp, T.pq]
            hd = d[:, None] + d[None, :] + T.occ @ J @ T.occ.T
            self._full = (Hs, V, hd)
            if T.N > 5000:  # about 4 GB each at 20 orbitals: keep the last three and rebuild the others when asked. No effect on numbers
                Ham._big = [w for w in Ham._big if w() is not None and w() is not self] + [weakref.ref(self)]
                for w in Ham._big[:-3]:
                    w()._full = None
                Ham._big = Ham._big[-3:]
        full = self._full
        return full


def e_tensor(T, idx):
    """E_m restricted to the strings idx: (M, K, K), symmetric in the last two."""
    K = len(idx)
    E = torch.zeros(T.M, K, K, dtype=DT, device=T.dev)
    m = T.mtab[idx][:, idx].to(torch.int64); s = T.stab[idx][:, idx].to(DT)
    a, b = torch.where(s != 0)
    E[m[a, b], a, b] = s[a, b]
    E[T.m_diag, torch.arange(K, device=T.dev)[:, None], torch.arange(K, device=T.dev)[:, None]] = T.occ[idx]
    return E


def _sigma(C, Hs, V, E):
    M, K, _ = E.shape
    X = torch.matmul(C, E)                       # (M,K,K): C E_n
    Y = (V @ X.reshape(M, -1)).reshape(M, K, K)  # sum_n V_mn C E_n
    return Hs @ C + C @ Hs + torch.einsum("mab,mbc->ac", E, Y), Y


def solve(H, idx, guess=None, tol=1e-8, maxit=60, fast=False):
    """Lowest symmetric (even-spin) Ritz vector on idx x idx. Returns (E_total, C, sorted idx).

    fast=True works in single precision to a loose tolerance: used only for the vectors that steer growth. Every
    reported energy comes from a double-precision solve."""
    if not fast and len(torch.unique(idx)) >= 60:  # cheap single-precision start, then polish in double precision
        _, c0, i0 = solve(H, idx, guess, fast=True)
        guess = (i0, c0)
    idx = torch.sort(torch.unique(idx)).values
    T = H.T; Hf, V, hdf = H.pieces()
    Hs = Hf[idx][:, idx]; hd = hdf[idx][:, idx]; E = e_tensor(T, idx); K = len(idx)
    X = torch.float32 if fast else DT
    if fast:
        tol = 2e-6
    rstop = 1e-3 if fast else 1e-5
    if guess is None:
        # Dense start: lowest vector over the 200 lowest diagonal determinants would be costlier; a unit vector is enough
        C = torch.zeros(K, K, dtype=DT, device=H.dev); j = int(hd.diagonal().argmin()); C[j, j] = 1.0
        C = C + 1e-3 * torch.exp(-(hd - hd.min()) * 3)
    else:
        oi, oc = guess
        pos = torch.full((T.N,), -1, dtype=torch.int64, device=H.dev); pos[idx] = torch.arange(K, device=H.dev)
        keep = pos[oi] >= 0; C = torch.zeros(K, K, dtype=DT, device=H.dev)
        k = pos[oi[keep]]; C[k[:, None], k[None, :]] = oc[keep][:, keep]
    C = 0.5 * (C + C.T); C = C / C.norm()
    C, Hs, V, E, hd = (z.to(X) for z in (C, Hs, V, E, hd))
    Vs, Ss = [C], [_sigma(C, Hs, V, E)[0]]
    e_old = None
    for _ in range(maxit):
        B = torch.stack([v.ravel() for v in Vs]); S = torch.stack([v.ravel() for v in Ss])
        P = (B @ S.T).cpu(); w, u = np.linalg.eigh(0.5 * (P + P.T).double().numpy())  # tiny matrix: far faster on the CPU
        e, u = float(w[0]), torch.as_tensor(u[:, 0], dtype=X, device=H.dev)
        C = (u @ B).reshape(K, K); sC = (u @ S).reshape(K, K)
        r = sC - e * C
        if r.norm() < rstop or (e_old is not None and abs(e - e_old) < tol and r.norm() < 1e-3):
            break
        e_old = e
        den = hd - e; den = torch.where(den.abs() < 1e-2, torch.full_like(den, 1e-2), den)
        t = r / den; t = 0.5 * (t + t.T)
        if len(Vs) >= 14:
            Vs, Ss = [C], [sC]; B = C.ravel()[None]
        for _ in range(2):
            t = t - (B.T @ (B @ t.ravel())).reshape(K, K)
        n = t.norm()
        if n < 1e-10:
            break
        t = t / n; Vs.append(t); Ss.append(_sigma(t, Hs, V, E)[0])
    C = C.to(DT)
    return float(e) + H.ecore, C / C.norm(), idx


def ext_scores(H, e, C, idx):
    """First-order quantities for every string outside idx: (ext index, PT2 score in mHa, first-order weight)."""
    T = H.T; Hf, V, hdf = H.pieces(); E = e_tensor(T, idx); K = len(idx)
    mask = torch.ones(T.N, dtype=torch.bool, device=H.dev); mask[idx] = False
    ext = torch.where(mask)[0]
    _, Y = _sigma(C, Hf[idx][:, idx], V, E)
    m = T.mtab[ext][:, idx].to(torch.int64); s = T.stab[ext][:, idx].to(DT)
    a, y = torch.where(s != 0)
    A = torch.sparse_coo_tensor(torch.stack([a, m[a, y] * K + y]), s[a, y], (len(ext), T.M * K)).coalesce()
    sig = Hf[ext][:, idx] @ C + torch.sparse.mm(A, Y.reshape(T.M * K, K))
    e_el = e - H.ecore
    den = torch.clamp(e_el - hdf[ext][:, idx], max=-1e-8)
    # determinant (x, x)
    sxx = torch.zeros(len(ext), dtype=DT, device=H.dev)
    # (x,x) = sum_{y,t} s_xy s_xt V[m_xy, m_xt] C[y,t], at most nel*nvir neighbours y in S
    nb = (s != 0).sum(1); L = int(nb.max()) if len(ext) else 0
    if L:
        top = torch.topk((s != 0).to(torch.int8), min(L, K), dim=1).indices
        sm = torch.gather(s, 1, top); mm = torch.gather(m, 1, top)
        for c in range(0, len(ext), 1024):
            t_, s_, m_ = top[c:c + 1024], sm[c:c + 1024], mm[c:c + 1024]
            sxx[c:c + 1024] = (s_[:, :, None] * s_[:, None, :] * V[m_[:, :, None], m_[:, None, :]] * C[t_[:, :, None], t_[:, None, :]]).sum((1, 2))
    dxx = torch.clamp(e_el - hdf[ext, ext], max=-1e-8)
    score = -(2 * (sig ** 2 / den).sum(1) + sxx ** 2 / dxx) * 1000
    w1 = ((sig / den) ** 2).sum(1) + (sxx / dxx) ** 2
    return ext, score, w1


def hb_scores(H, C, idx, k=8):
    """Heat-bath string score from the k heaviest parents, same formula as ritzrl.heatbath (0 = not a candidate)."""
    T = H.T; h1, h2 = H.h1, H.h2; Hf, _, _ = H.pieces()
    w = (C ** 2).sum(1); par = torch.argsort(-w)[:k]
    best = torch.zeros(T.N, dtype=DT, device=H.dev); looked = 0
    F2 = 2 * h2.diagonal(dim1=2, dim2=3) - torch.einsum("pkkq->pqk", h2)
    for j in par:
        y = int(idx[j]); occ = T.occ[y]; sw = torch.sqrt(w[j])
        o, v = torch.where(occ > 0)[0], torch.where(occ == 0)[0]
        # orbital pair (p occupied, q virtual)
        f = h1 + (F2 * occ).sum(2) - torch.einsum("pqp->pq", F2) + torch.einsum("pqpp->pq", h2)
        opp = h2[:, :, o][:, :, :, v].abs().amax((2, 3))
        sc1 = torch.maximum(f.abs(), opp)
        row = Hf[:, y].abs() * (T.stab[:, y] == 0)
        nd = T.nel - (T.occ @ occ).round()
        row = torch.where(nd == 2, row, torch.zeros_like(row))
        xs = torch.where(T.stab[:, y] != 0)[0]
        ox = T.occ[xs]; p = ((occ - ox) > 0).to(torch.int8).argmax(1); q = ((ox - occ) > 0).to(torch.int8).argmax(1)
        row[xs] = sc1[p, q]
        best = torch.maximum(best, sw * row)
        looked += len(o) * len(v) * (2 * len(o) + len(o) * len(v)) + len(o) * (len(o) - 1) * len(v) * (len(v) - 1) // 2
    best[idx] = 0
    return best, looked


def hf_index(T):
    return torch.tensor([0], device=T.dev)  # lowest orbitals filled is the smallest integer


def grow(H, sizes, rule="pt2", asci=False, start=None, per=10, guess=None):
    """Grow to each target size. rule: pt2 (all outside strings), pool (PT2 inside the heat-bath pool), hb.
    asci: keep-top refinement at each recorded size. Returns {size: (E, C, idx)} and cost counters."""
    T = H.T; cost = dict(solves=0, lookups=0)
    idx = hf_index(T) if start is None else start
    e, C, idx = solve(H, idx, guess); cost["solves"] += 1
    out = {}
    for size in sorted(sizes):
        while len(idx) < size:
            n = min(per if len(idx) >= 20 else 5, size - len(idx))
            if rule == "hb":
                sc, lk = hb_scores(H, C, idx); ext = torch.arange(T.N, device=H.dev); cost["lookups"] += lk
            else:
                ext, sc, _ = ext_scores(H, e, C, idx)
                if rule == "pool":
                    h, lk = hb_scores(H, C, idx); cost["lookups"] += lk + int((h > 0).sum()) * len(idx)
                    sc = torch.where(h[ext] > 0, sc, torch.zeros_like(sc))
                else:
                    cost["lookups"] += T.N ** 2
            add = ext[torch.argsort(-sc)[:n]]
            e, C, idx = solve(H, torch.cat([idx, add]), (idx, C), fast=True); cost["solves"] += 1
        e, C, idx = solve(H, idx, (idx, C))
        out[size] = (e, C, idx)
        if asci:
            out[size] = keep_top(H, e, C, idx, cost)
    return out, cost


def keep_top(H, e, C, idx, cost=None, iters=8):
    for _ in range(iters):
        ext, _, w1 = ext_scores(H, e, C, idx)
        allw = torch.cat([(C ** 2).sum(1), w1]); alls = torch.cat([idx, ext])
        new = torch.sort(alls[torch.argsort(-allw)[:len(idx)]]).values
        if cost is not None:
            cost["lookups"] += H.T.N ** 2
        if torch.equal(new, idx):
            break
        e2, C2, i2 = solve(H, new, (idx, C))
        if cost is not None:
            cost["solves"] += 1
        if e2 >= e - 1e-9:
            break
        e, C, idx = e2, C2, i2
    return e, C, idx


def ritz_energy(h1, h2, T, idx, C):
    """<C|H(h1,h2)|C> as a differentiable function of the integrals (C fixed). Linear in h1, h2."""
    K = len(idx); occ = T.occ[idx]
    pos = torch.full((T.N,), -1, dtype=torch.int64, device=T.dev); pos[idx] = torch.arange(K, device=T.dev)
    CC = C @ C.T
    J = torch.einsum("iijj->ij", h2); Kx = torch.einsum("ijji->ij", h2)
    d = occ @ h1.diagonal() + 0.5 * ((occ @ (J - Kx)) * occ).sum(1)
    e = 2 * (d * CC.diagonal()).sum()
    k = (pos[T.sx] >= 0) & (pos[T.sy] >= 0)
    G = h2.diagonal(dim1=2, dim2=3) - torch.einsum("pkkq->pqk", h2)
    p, q, x, y = T.sp[k], T.sq[k], pos[T.sx[k]], pos[T.sy[k]]
    e = e + 2 * (T.ss[k] * (h1[p, q] + (G[p, q] * occ[y]).sum(1)) * CC[x, y]).sum()
    k = (pos[T.dx] >= 0) & (pos[T.dy] >= 0)
    e = e + 2 * (T.ds[k] * (h2[T.dp1[k], T.dq1[k], T.dp2[k], T.dq2[k]] - h2[T.dp1[k], T.dq2[k], T.dp2[k], T.dq1[k]])
                 * CC[pos[T.dx[k]], pos[T.dy[k]]]).sum()
    E = e_tensor(T, idx)
    V = h2[T.pp, T.pq][:, T.pp, T.pq]
    X = torch.matmul(C, E).reshape(T.M, -1); Z = torch.matmul(E, C).reshape(T.M, -1)
    # <C| sum V_mn E_m C E_n> = sum_mn V_mn <E_m C, C E_n>
    return e + (V * (Z @ X.T)).sum()


def rdms(H, C, idx):
    """dE/dh1 (the spin-summed 1-RDM) and dE/dh2 at fixed C."""
    h1 = H.h1.clone().requires_grad_(True); h2 = H.h2.clone().requires_grad_(True)
    e = ritz_energy(h1, h2, H.T, idx, C)
    g1, g2 = torch.autograd.grad(e, (h1, h2))
    return 0.5 * (g1 + g1.T), g2, float(e) + H.ecore


def orb_grad(H, C, idx, g=None):
    """Gradient of the Ritz energy with respect to kappa at U = exp(kappa), kappa antisymmetric, C fixed. g: (g1, g2) from rdms if already known."""
    g1, g2 = rdms(H, C, idx)[:2] if g is None else g
    h1, h2 = H.h1, H.h2
    # h1' = U^T h1 U etc. dE/dU at U = 1
    A = 2 * h1 @ g1
    A = A + torch.einsum("pqrs,iqrs->pi", h2, g2) + torch.einsum("qprs,qirs->pi", h2, g2)
    A = A + torch.einsum("rsqp,rsqi->pi", h2, g2) + torch.einsum("rspq,rsiq->pi", h2, g2)
    return A - A.T


def natural_orbitals(H, C, idx):
    g1, _, _ = rdms(H, C, idx)
    n, U = torch.linalg.eigh(g1)
    n, U = n.flip(0), U.flip(1)
    return U, n
