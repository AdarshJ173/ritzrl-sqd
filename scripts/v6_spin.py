"""Phase 6 spin completion (after arXiv 2611.18071, adapted to a closed-shell string space).
A determinant (a, b) with doubly occupied D = a & b and open shells O = a ^ b has M_S = 0 spin partners
(D | X, D | O \\ X) for every half X of O. The string space S x S holds the full spin family of (a, b) only if every
D | X is in S. spin_fill adds partner strings of the heaviest determinants, heaviest parent first, until m strings
are added, then re-solves."""
from itertools import combinations
import numpy as np


def partner_strings(a, b):
    D, O = a & b, a ^ b
    bits = [i for i in range(O.bit_length()) if O >> i & 1]
    out = []
    for X in combinations(bits, len(bits) // 2):
        s = D
        for i in X:
            s |= 1 << i
        out.append(s)
    return out


def spin_fill(space, c, strs, m, ledger=None):
    from ritzrl.v4.refinement import solve
    have = set(int(s) for s in strs)
    w = c ** 2
    order = np.argsort(-w, axis=None)
    add = []
    for idx in order:
        i, j = divmod(int(idx), len(strs))
        if w[i, j] < 1e-10 or len(add) >= m:
            break
        for s in partner_strings(int(strs[i]), int(strs[j])):
            if s not in have:
                have.add(s); add.append(s)
                if len(add) >= m:
                    break
    e, c2, s2 = solve(space, np.concatenate([strs, np.array(add, dtype=np.int64)]), prev=(strs, c), ledger=ledger)
    return e, c2, s2, len(add)


def closure_gap(c, strs):
    """Weight of determinants whose spin family is not complete in strs x strs."""
    have = set(int(s) for s in strs)
    w = c ** 2
    miss = 0.0
    for i in range(len(strs)):
        for j in range(len(strs)):
            if w[i, j] > 1e-12 and any(s not in have for s in partner_strings(int(strs[i]), int(strs[j]))):
                miss += w[i, j]
    return float(miss)
