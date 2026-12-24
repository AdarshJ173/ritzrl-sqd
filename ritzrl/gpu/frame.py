"""RitzRL frame policy: a small network that turns the orbitals before strings are picked.

One step at a fixed cheap budget:
  1. grow K0 strings with heat-bath + ASCI in the current orbitals and solve,
  2. go to the natural orbitals of that solution,
  3. rotate further by exp(kappa), kappa_pq = sum_k phi_k(inv_pq) o_k,pq - (p <-> q).
o_k are pair quantities that change sign with either orbital (Fock and gradient elements, (pq|pp) integrals, ...), inv
are sign-free numbers, so the output is well defined whatever signs the orbitals carry, and it applies to any number
of orbitals. The last layer starts at zero except a small dipole bias, so training starts next to natural orbitals +
heat-bath + ASCI.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import engine as E

N_ODD, N_INV = 13, 17
GAUGE = True
SEED_DIPOLE = 0.05  # small non-zero start: by symmetry the energy is flat to first order along symmetry-breaking turns


def no_frame(H, C, idx):
    """Rotate H to the natural orbitals of (C, idx). Returns (H_no, occupations, gradient matrix in the new frame, U)."""
    g1, _, _ = E.rdms(H, C, idx)
    A = E.orb_grad(H, C, idx)
    n, U = torch.linalg.eigh(g1); n, U = n.flip(0), U.flip(1)
    Hn = H.rotated(U)
    if GAUGE:
        Hn, R = l1_gauge(Hn, n); U = U @ R
        n = ((R ** 2).T @ n)
    return Hn, n, U.T @ A @ U, U


def l1_gauge(H, n, sweeps=3, grid=30):
    """Fix the angle inside every (near-)degenerate pair of natural orbitals by minimising sum |(pq|rs)|.

    Natural orbitals are undefined inside a degenerate pair, so without this the starting frame is random there. Purely
    classical and applied to the baseline as well as to the policy. Returns (H, U)."""
    N = len(n); U = torch.eye(N, dtype=E.DT, device=n.device)
    F = H.h1 + torch.einsum("pqrr,r->pq", H.h2, n) - 0.5 * torch.einsum("prqr,r->pq", H.h2, n); f = F.diagonal()
    pairs = [(p, q) for p in range(N) for q in range(p + 1, min(p + 4, N))
             if abs(float(n[p] - n[q])) < 0.02 * max(0.05, float(n[p] * (2 - n[p]))) + 2e-4 and abs(float(f[p] - f[q])) < 0.02]
    if not pairs:
        return H, U
    h1, h2 = H.h1, H.h2; th = torch.linspace(-np.pi / 4, np.pi / 4, grid + 1, dtype=E.DT, device=n.device)
    c, s = torch.cos(th), torch.sin(th)
    for _ in range(sweeps):
        moved = 0.0
        for p, q in pairs:
            R = torch.eye(N, dtype=E.DT, device=n.device).repeat(len(th), 1, 1)
            R[:, p, p] = c; R[:, q, q] = c; R[:, p, q] = s; R[:, q, p] = -s
            t = h2[None].expand(len(th), N, N, N, N)
            for _ in range(4):
                t = torch.einsum("bpqrs,bpi->bqrsi", t, R)
            v = t.abs().sum((1, 2, 3, 4)); i = int(v.argmin())
            if v[i] < v[grid // 2] - 1e-9:
                h2 = t[i]; h1 = R[i].T @ h1 @ R[i]; U = U @ R[i]; moved = max(moved, abs(float(th[i])))
        if moved < 1e-3:
            break
    return E.Ham(h1, h2, H.nel, H.dev, H.ecore, None if H.x is None else U.T @ H.x @ U), U


def boys(H, n, groups):
    """Boys localisation (maximise sum_p |<p|r|p>|^2) inside each group of orbitals, by Jacobi turns. Classical."""
    X = H.x.cpu().numpy().copy(); N = X.shape[1]; U = np.eye(N)
    for _ in range(60):
        big = 0.0
        for g in groups:
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    p, q = g[i], g[j]; d = 0.5 * (X[:, p, p] - X[:, q, q]); o = X[:, p, q]
                    a, b = float(o @ o - d @ d), float(2 * d @ o)
                    if abs(a) + abs(b) < 1e-12:
                        continue
                    t = 0.25 * np.arctan2(b, -a)  # maximises the sum along this pair
                    if abs(t) < 1e-7:
                        continue
                    c, s = np.cos(t), np.sin(t); G = np.eye(N); G[p, p] = G[q, q] = c; G[q, p] = s; G[p, q] = -s
                    X = G.T @ X @ G; U = U @ G; big = max(big, abs(t))
        if big < 1e-5:
            break
    U = torch.as_tensor(U, dtype=E.DT, device=H.dev)
    return H.rotated(U), U


def features(H, n, A):
    """(odd [N_ODD, p, q], inv [p, q, N_INV]) in the frame of H, with occupations n and orbital gradient A."""
    h2 = H.h2; N = len(n)
    J = torch.einsum("pqrr->pqr", h2); Kx = torch.einsum("prqr->pqr", h2)
    F = H.h1 + J @ n - 0.5 * Kx @ n
    f = F.diagonal()
    pp = torch.einsum("pqpp->pq", h2); qq = pp.T
    hole = 2 - n; ent = n * hole
    gap = (f[None, :] - f[:, None]).abs()
    d = gap + 0.2
    off = 1 - torch.eye(N, dtype=E.DT, device=n.device)
    raw = [A / d, F / d, pp / d, qq / d, (J @ ent) / d, (Kx @ ent) / d, A, F, pp, qq]
    # Dipole matrices along their own principal axes: the only inputs that can mix orbitals of different spatial symmetry.
    # Flipping an axis gives the mirror image, which has the same energy.
    X = H.x - torch.diag_embed((H.x.diagonal(dim1=1, dim2=2) @ n / n.sum())[:, None].expand(3, N))
    _, ax = torch.linalg.eigh(torch.einsum("apq,bpq->ab", X, X)); X = torch.einsum("ab,apq->bpq", ax, X)
    odd = torch.cat([torch.stack(raw), X]) * off
    Jd = torch.einsum("ppqq->pq", h2); Kd = torch.einsum("pqpq->pq", h2)
    ex = lambda v: v[:, None].expand(N, N)  # noqa: E731
    lg = lambda v: torch.log10(v.abs() + 1e-6) / 3 + 1  # noqa: E731
    inv = torch.stack([ex(n) - 1, ex(n).T - 1, lg(ex(ent)), lg(ex(ent).T), ex(f) / 2, ex(f).T / 2, torch.log(d),
                       Jd - 0.5, Kd * 5, lg(A), lg(F * off), lg(pp * off), lg(qq * off),
                       torch.full((N, N), float(N) / 16, dtype=E.DT, device=n.device), *[lg(x * off) for x in X]], -1)
    return odd, inv


def _start(layer):
    nn.init.zeros_(layer.weight); nn.init.zeros_(layer.bias)
    with torch.no_grad():
        layer.bias[-3:] = SEED_DIPOLE


class FramePolicy(nn.Module):
    def __init__(self, hidden=48, cap=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_INV, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, N_ODD)).double()
        _start(self.net[-1])
        self.cap = cap

    def forward(self, odd, inv):
        k = (self.net(inv).permute(2, 0, 1) * odd).sum(0)
        k = k - k.T
        return self.cap * torch.tanh(k / self.cap)


class FrameNet(nn.Module):
    """FramePolicy plus rounds of message passing, so the turn of one pair can depend on the others.

    Orbital states s_p are sign-free; they are updated from sum_q w(inv_pq, s_p, s_q), and the pair network sees s_p, s_q."""

    def __init__(self, hidden=48, rounds=2, cap=0.5, d=16):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hidden), nn.SiLU(), nn.Linear(hidden, o))  # noqa: E731
        self.msg = nn.ModuleList([mlp(N_INV + 2 * d, d) for _ in range(rounds)])
        self.upd = nn.ModuleList([mlp(2 * d, d) for _ in range(rounds)])
        self.out = nn.Sequential(nn.Linear(N_INV + 2 * d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, N_ODD))
        _start(self.out[-1])
        self.double(); self.cap, self.d = cap, d

    def forward(self, odd, inv):
        N = inv.shape[0]; s = torch.zeros(N, self.d, dtype=inv.dtype, device=inv.device)
        cat = lambda s: torch.cat([inv, s[:, None].expand(N, N, -1), s[None].expand(N, N, -1)], -1)  # noqa: E731
        for m, u in zip(self.msg, self.upd):
            s = s + u(torch.cat([s, m(cat(s)).sum(1) / 8], -1))
        k = (self.out(cat(s)).permute(2, 0, 1) * odd).sum(0); k = k - k.T
        return self.cap * torch.tanh(k / self.cap)


def make_policy(arch, hidden):
    return FramePolicy(hidden) if arch == "pair" else FrameNet(hidden)


def rotate_diff(h1, h2, U):
    h1 = U.T @ h1 @ U
    for _ in range(4):  # rotate one index at a time and cycle
        h2 = torch.einsum("pqrs,pi->qrsi", h2, U)
    return h1, h2


def final_energy(H, K, rule="hb", cost=None, start=None):
    out, c = E.grow(H, [K], rule=rule, asci=True, start=start)
    if cost is not None:
        for k in c:
            cost[k] = cost.get(k, 0) + c[k]
    return out[K]


def reward_loss(H_no, kappa, K):
    """Energy at K strings in the frame exp(kappa), with its exact gradient in kappa (strings and vector relaxed,
    Hellmann-Feynman). Returns (differentiable energy in Ha, (H, e, C, idx) reached)."""
    U = torch.linalg.matrix_exp(kappa)
    HR = H_no.rotated(U.detach())
    e, C, idx = final_energy(HR, K)
    h1, h2 = rotate_diff(H_no.h1, H_no.h2, U)
    return E.ritz_energy(h1, h2, H_no.T, idx, C), (HR, e, C, idx)


@torch.no_grad()
def apply(policy, H, K0, steps, cost=None, start=None):
    """Frozen use: `steps` rounds of seed solve + rotation. policy None = plain iterated natural orbitals."""
    for t in range(steps):
        e, C, idx = final_energy(H, K0, cost=cost, start=start if t == 0 else None)
        with torch.enable_grad():
            Hn, n, A, _ = no_frame(H, C, idx)
        if policy is not None:
            k = policy(*features(Hn, n, A)); Hn = Hn.rotated(torch.linalg.matrix_exp(k))
        H = Hn
    return H
