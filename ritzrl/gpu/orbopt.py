"""Orbital optimisation of a product subspace: the expensive per-molecule search that a frozen model would replace."""
from __future__ import annotations

import torch

from . import engine as E


def hess_diag(H, g1):
    """Rough positive diagonal Hessian for pair rotations from the mean-field-like Fock matrix and occupations."""
    F = H.h1 + torch.einsum("pqrs,rs->pq", H.h2, g1) - 0.5 * torch.einsum("psrq,rs->pq", H.h2, g1)
    f, n = F.diagonal(), g1.diagonal()
    d = 2 * (n[:, None] - n[None, :]) * (f[None, :] - f[:, None])
    return d.abs() + 0.2


def optimise(H, e, C, idx, steps=40, mem=8, tol=2e-6, cost=None, max_kappa=0.3, max_solves=None):
    """L-BFGS over orbital rotations at fixed strings, vector re-solved each step. Returns (H, e, C, idx, U, trace)."""
    n = H.h1.shape[0]; U = torch.eye(n, dtype=E.DT, device=H.dev); iu = torch.triu_indices(n, n, 1, device=H.dev)
    S, Yv, trace = [], [], [e]
    g = E.orb_grad(H, C, idx)[iu[0], iu[1]]
    g1, _, _ = E.rdms(H, C, idx); d = hess_diag(H, g1)[iu[0], iu[1]]
    for _ in range(steps):
        if max_solves is not None and cost["solves"] >= max_solves:
            break
        q = g.clone(); al = []
        for s, y in zip(reversed(S), reversed(Yv)):
            a = (s @ q) / (s @ y); al.append(a); q = q - a * y
        q = q / d
        for (s, y), a in zip(zip(S, Yv), reversed(al)):
            q = q + s * (a - (y @ q) / (s @ y))
        step = -q
        if step @ g >= 0:
            step = -g / d; S, Yv = [], []
        m = float(step.abs().max()); step = step * min(1.0, max_kappa / m)
        t, ok = 1.0, False
        for _ in range(6):
            if max_solves is not None and cost["solves"] >= max_solves:
                break
            k = torch.zeros(n, n, dtype=E.DT, device=H.dev); k[iu[0], iu[1]] = t * step; k = k - k.T
            R = torch.linalg.matrix_exp(k); H2 = H.rotated(R); e2, C2, _ = E.solve(H2, idx, (idx, C))
            if cost is not None:
                cost["solves"] += 1
            if e2 < e - 1e-10:
                ok = True; break
            t *= 0.3
        if not ok:
            if S:
                S, Yv = [], []; continue
            break
        g_new = E.orb_grad(H2, C2, idx)[iu[0], iu[1]]
        s, y = t * step, g_new - g
        if s @ y > 1e-10:
            S.append(s); Yv.append(y); S, Yv = S[-mem:], Yv[-mem:]
        de = e - e2; H, e, C, g, U = H2, e2, C2, g_new, U @ R; trace.append(e)
        if de < tol:
            break
    return H, e, C, idx, U, trace


def alternate(H, K, rounds=4, steps=25, rule="hb", start=None, cost=None):
    """Alternate string selection (rule + ASCI keep-top) and orbital optimisation at K strings."""
    n = H.h1.shape[0]; U = torch.eye(n, dtype=E.DT, device=H.dev); best = None; hist = []
    for _ in range(rounds):
        out, c = E.grow(H, [K], rule=rule, asci=True)
        if cost is not None:
            cost["solves"] += c["solves"]; cost["lookups"] += c["lookups"]
        e, C, idx = out[K]; hist.append(e)
        if best is None or e < best[1]:
            best = (H, e, C, idx, U)
        H, e, C, idx, R, _ = optimise(H, e, C, idx, steps=steps, cost=cost); U = U @ R; hist.append(e)
        if e < best[1]:
            best = (H, e, C, idx, U)
    return best, hist
