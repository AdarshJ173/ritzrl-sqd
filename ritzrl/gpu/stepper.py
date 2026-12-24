"""RitzRL stepper: a frozen network that replaces the classical orbital optimiser between two string selections.

State: orbitals (H), strings idx, vector C. One step reads pair quantities, turns the orbitals by exp(kappa) and re-solves
once on the same strings, so a step costs exactly one subspace solve, the same as one accepted L-BFGS step. After m
steps strings are picked again in the new orbitals. The reward of a step is the Ritz energy it reaches.
Training starts at the tuned classical optimiser itself: the network receives the L-BFGS turn as an input and its first output
is that turn (up to a smooth cap), so anything it gains is learned on top of the strongest rival.
"""
from __future__ import annotations

import torch
from torch import nn

from . import engine as E
from .frame import rotate_diff

N_ODD, N_INV = 18, 27
FLOOR = 0.01  # curvature floor of the tuned classical optimiser whose direction the network starts from


class State:
    """H, C, idx, e plus memory of the last step (gradient and turn)."""

    def __init__(self, H, e, C, idx, t=0, A_prev=None, k_prev=None, mem=(), floor=FLOOR, radius=0.3):
        self.floor, self.radius = floor, radius; self.H, self.e, self.C, self.idx, self.t = H, e, C, idx, t
        self.g1, self.g2, _ = E.rdms(H, C, idx); self.A = E.orb_grad(H, C, idx, (self.g1, self.g2))
        z = torch.zeros_like(self.A); self.A_prev, self.k_prev = (z if A_prev is None else A_prev), (z if k_prev is None else k_prev)
        # L-BFGS memory (step, gradient change), exactly as the classical rival keeps it, and its proposed turn
        n = self.g1.diagonal(); f = (H.h1 + torch.einsum("pqrs,rs->pq", H.h2, self.g1) - 0.5 * torch.einsum("psrq,rs->pq", H.h2, self.g1)).diagonal()
        self.d0 = 2 * ((n[:, None] - n[None]) * (f[None] - f[:, None])).abs()
        self.mem = list(mem)
        if t > 0:
            y = self.A - self.A_prev
            if float((self.k_prev * y).sum()) > 2e-10:
                self.mem = (self.mem + [(self.k_prev, y)])[-8:]
        self.propose()

    def propose(self):
        floor, radius = self.floor, self.radius; q, al = self.A.clone(), []
        for sk, yk in reversed(self.mem):
            a = (sk * q).sum() / (sk * yk).sum(); al.append(a); q = q - a * yk
        q = q / (self.d0 + floor)
        for (sk, yk), a in zip(self.mem, reversed(al)):
            q = q + sk * (a - (yk * q).sum() / (sk * yk).sum())
        if float((q * self.A).sum()) <= 0:
            q = self.A / (self.d0 + floor)
        self.q = -q * min(1.0, radius / (float(q.abs().max()) + 1e-12))


def features(s):
    H, g1, A = s.H, s.g1, s.A; h2 = H.h2; n = g1.diagonal(); N = len(n)
    J = torch.einsum("pqrr->pqr", h2); Kx = torch.einsum("prqr->pqr", h2)
    F = H.h1 + torch.einsum("pqrs,rs->pq", h2, g1) - 0.5 * torch.einsum("psrq,rs->pq", h2, g1)
    f = F.diagonal(); pp = torch.einsum("pqpp->pq", h2); qq = pp.T; ent = (n * (2 - n)).clamp(min=0)
    off = 1 - torch.eye(N, dtype=E.DT, device=n.device); gap = (f[None] - f[:, None]).abs()
    d = 2 * ((n[:, None] - n[None]) * (f[None] - f[:, None])).abs() + 0.2
    X = H.x - torch.diag_embed((H.x.diagonal(dim1=1, dim2=2) @ n / n.sum())[:, None].expand(3, N))
    _, ax = torch.linalg.eigh(torch.einsum("apq,bpq->ab", X, X).cpu()); X = torch.einsum("ab,apq->bpq", ax.to(n.device), X)
    w = gap + 0.2
    odd = torch.stack([s.q, A / (s.d0 + FLOOR), A / d, A, s.k_prev, (A - s.A_prev) / d, s.A_prev / d, g1, F / w, pp / w, qq / w, (J @ ent) / w, (Kx @ ent) / w,
                       (F @ g1 - g1 @ F) / d, F, *X]) * off
    lg = lambda v: torch.log10(v.abs() + 1e-6) / 3 + 1  # noqa: E731
    ex = lambda v: v[:, None].expand(N, N)  # noqa: E731
    Jd = torch.einsum("ppqq->pq", h2); Kd = torch.einsum("pqpq->pq", h2)
    c = lambda v: torch.full((N, N), float(v), dtype=E.DT, device=n.device)  # noqa: E731
    inv = torch.stack([lg(s.q), torch.log(s.d0 + FLOOR) / 3, ex(n) - 1, ex(n).T - 1, lg(ex(ent)), lg(ex(ent).T), ex(f) / 2, ex(f).T / 2, torch.log(d), torch.log(w), Jd - 0.5, Kd * 5,
                       lg(A * off), lg(s.A_prev), lg(s.k_prev), lg((A - s.A_prev) * off), lg(g1 * off), lg(F * off), lg(pp * off), lg(qq * off),
                       torch.tanh(20 * s.k_prev * A) , *[lg(x * off) for x in X], c(min(s.t, 6) / 6), c(s.t == 0), lg(c(float(A.norm())))], -1)
    return odd, inv


class Stepper(nn.Module):
    def __init__(self, hidden=64, rounds=2, d=16, cap=0.5):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, hidden), nn.SiLU(), nn.Linear(hidden, o))  # noqa: E731
        self.msg = nn.ModuleList([mlp(N_INV + 2 * d, d) for _ in range(rounds)]); self.upd = nn.ModuleList([mlp(2 * d, d) for _ in range(rounds)])
        self.out = nn.Sequential(nn.Linear(N_INV + 2 * d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, N_ODD))
        nn.init.zeros_(self.out[-1].weight); nn.init.zeros_(self.out[-1].bias)
        with torch.no_grad():
            self.out[-1].bias[0] = 0.5  # with the antisymmetrisation below this is exactly the tuned L-BFGS turn
        self.double(); self.d, self.cap = d, cap

    def forward(self, odd, inv):
        N = inv.shape[0]; s = torch.zeros(N, self.d, dtype=inv.dtype, device=inv.device)
        cat = lambda s: torch.cat([inv, s[:, None].expand(N, N, -1), s[None].expand(N, N, -1)], -1)  # noqa: E731
        for m, u in zip(self.msg, self.upd):
            s = s + u(torch.cat([s, m(cat(s)).sum(1) / 8], -1))
        k = (self.out(cat(s)).permute(2, 0, 1) * odd).sum(0); k = k - k.T
        return self.cap * torch.tanh(k / self.cap)


def step(pol, s, train=False):
    """One turn plus one solve on the same strings. With train=True also returns the energy as a differentiable number."""
    with torch.set_grad_enabled(train):
        k = s.q if pol is None else pol(*features(s)) * (s.radius / 0.3 if s.radius < 0.3 else 1.0); U = torch.linalg.matrix_exp(k)
    HR = s.H.rotated(U.detach()); e, C, idx = E.solve(HR, s.idx, (s.idx, s.C))
    new, loss = State(HR, e, C, idx, s.t + 1, s.A, k.detach(), s.mem, s.floor, s.radius), None
    if train:  # the energy is linear in the integrals, so the density matrices the new state already holds give its value and its exact gradient
        h1, h2 = rotate_diff(s.H.h1, s.H.h2, U); loss = (new.g1 * h1).sum() + (new.g2 * h2).sum()
    return new, loss


def retreat(best, trial):
    """The last turn raised the energy: stand at the best frame again, keep what the failed trial taught about curvature, halve the radius."""
    y = trial.A - trial.A_prev; mem = best.mem + [(trial.k_prev, y)] if trial.t == best.t + 1 and float((trial.k_prev * y).sum()) > 2e-10 else best.mem
    s = State(best.H, best.e, best.C, best.idx, best.t, best.A_prev, best.k_prev, (), best.floor, trial.radius / 2)
    s.mem = mem[-8:]; s.propose(); return s


def run(pol, H, e, C, idx, m, cost=None, uphill="reset", path=None, floor=FLOOR, radius=0.3):
    """m frozen steps, exactly m solves; returns the best frame seen (energies are variational, so the lowest is always the best).
    pol=None is the safeguarded classical optimiser: the L-BFGS turn inside a trust radius, no line search, so no solve is thrown away.
    uphill: "reset" goes back only when far uphill (2 mHa) and forgets; "back" goes back on any rise and shrinks the radius; "tr" does so when far uphill."""
    s = best = State(H, e, C, idx, floor=floor, radius=radius)
    for _ in range(m):
        s, _ = step(pol, s)
        if cost is not None:
            cost["solves"] += 1
        if s.e < best.e:
            best = s
        elif uphill == "reset" and s.e > best.e + 2e-3:
            s = State(best.H, best.e, best.C, best.idx, t=0, floor=floor, radius=radius)
        elif uphill == "back" or uphill == "tr" and s.e > best.e + 2e-3:
            s = retreat(best, s)
        if path is not None:
            path.append(best)
    return best
