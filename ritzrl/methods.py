"""Start states and the four ways of growing an SQD subspace."""
from __future__ import annotations

import pickle
from functools import lru_cache

import numpy as np
import torch

from .sqd import all_strings, popcount, sqd, subspace_energy
from .generator import Generator, bits_to_int, orbital_features

K0, ROUNDS, PER_ROUND = 40, 4, 10


@lru_cache(maxsize=None)
def load(name: str, r: float):
    with open(f"data/{name}_{r:.3f}.pkl", "rb") as f:
        return pickle.load(f)


def sample_occ(space, alpha, beta):
    raw = np.concatenate([alpha, beta])
    good = raw[popcount(raw) == space.nelec[0]]
    return ((good[:, None] >> np.arange(space.norb)) & 1).mean(axis=0)


@lru_cache(maxsize=None)
def start(name: str, r: float, p: float, seed: int, k0: int = K0):
    d = load(name, r)
    space = d["space"]
    al, be = d["samples"][p]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(al), size=len(al) // 2, replace=False)  # seed = which half of the shots
    e, strs, occ = sqd(space, al[idx], be[idx], k0, seed=seed)
    return space, e, strs, occ, sample_occ(space, al[idx], be[idx])


def propose_random(space, strs, occ, occ_samp, n, rng, **_):
    pool = np.setdiff1d(all_strings(space.norb, space.nelec[0]), strs)
    return rng.choice(pool, size=min(n, len(pool)), replace=False)


def propose_heuristic(space, strs, occ, occ_samp, n, rng, **_):
    pool = np.setdiff1d(all_strings(space.norb, space.nelec[0]), strs)
    o = np.clip(occ, 1e-6, 1 - 1e-6)
    bits = (pool[:, None] >> np.arange(space.norb)) & 1
    score = bits @ np.log(o) + (1 - bits) @ np.log(1 - o)
    return pool[np.argsort(-score)[:n]]


def propose_generator(space, strs, occ, occ_samp, n, rng, model=None, n_draw=256, **_):
    feats = torch.tensor(orbital_features(space, occ, occ_samp, strs))
    torch.manual_seed(int(rng.integers(1 << 30)))
    with torch.no_grad():
        bits, logp = model(feats, space.nelec[0], n_draw)
    ints = bits_to_int(bits)
    lp = logp.numpy()
    best = {}
    for s, l in zip(ints, lp):
        if s not in best or l > best[s]:
            best[s] = l
    have = set(int(x) for x in strs)
    cand = sorted((l, s) for s, l in best.items() if s not in have)[::-1]
    out = [s for _, s in cand[:n]]
    if len(out) < n:  # top up from heuristic if the model collapsed
        extra = propose_heuristic(space, np.union1d(strs, out), occ, occ_samp, n - len(out), rng)
        out += list(extra)
    return np.array(out, dtype=np.int64)


def propose_pt2(space, strs, occ, occ_samp, n, rng, **_):
    """AS-SQD-style Epstein-Nesbet acquisition: the n strings with the largest PT2 score."""
    from .pt2 import solve, string_scores
    e, c, s, _ = solve(space, strs)
    pool, sc, _ = string_scores(space, e, c, s)
    return pool[np.argsort(-sc)[:n]]


def classical_sci(name, r, n_total, per_round=PER_ROUND):
    """Purely classical selected CI in string space: start from the HF string and
    add the per_round best PT2 strings until n_total strings. No quantum samples."""
    from .pt2 import solve, string_scores
    space = load(name, r)["space"]
    strs = np.array([(1 << space.nelec[0]) - 1], dtype=np.int64)
    e, c, strs, _ = solve(space, strs)
    traj = [(len(strs), e)]
    while len(strs) < n_total:
        pool, sc, _ = string_scores(space, e, c, strs)
        k = min(per_round, n_total - len(strs))
        e, c, strs, _ = solve(space, np.union1d(strs, pool[np.argsort(-sc)[:k]]))
        traj.append((len(strs), e))
    return space, traj


PROPOSERS = {"pt2": propose_pt2, "random": propose_random, "heuristic": propose_heuristic, "ritzrl": propose_generator}


def grow(name, r, p, seed, method, model=None, added=None):
    """Return energy trajectory (list over rounds) for one method.
    If `added` is a list, (round, string, energy drop mHa) records are appended to it."""
    space, e, strs, occ, occ_samp = start(name, r, p, seed)
    rng = np.random.default_rng(seed + 12345)
    traj = [(len(strs), e)]
    if method == "more_shots":
        d = load(name, r)
        al, be = d["samples"][p]
        idx = np.random.default_rng(seed).choice(len(al), size=len(al) // 2, replace=False)
        for k in range(1, ROUNDS + 1):
            ek, s, _ = sqd(space, al[idx], be[idx], K0 + k * PER_ROUND, seed=seed)
            traj.append((len(s), ek))
        return space, traj
    for _ in range(ROUNDS):
        new = PROPOSERS[method](space, strs, occ, occ_samp, PER_ROUND, rng, model=model)
        strs = np.union1d(strs, new)
        e_prev = e
        e, occ = subspace_energy(space, strs)
        traj.append((len(strs), e))
        if added is not None:
            added += [(len(traj) - 1, int(x), (e_prev - e) * 1000) for x in new]
    return space, traj
