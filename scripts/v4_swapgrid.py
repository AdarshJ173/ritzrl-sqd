"""Same-size refinement headroom across bonds and seeds, with cost.

For each (bond, seed): grow PT2 and heat-bath (top-8 parents) from the quantum start in
steps of 10 strings. At each checkpoint B, refine a copy of each grown set at fixed size with
  - keep_top: ASCI-style deterministic baseline (first-order weights, keep the B heaviest)
  - swap_pt2: drop 10 lightest / add top-10 PT2, halve on failure
  - swap_hb : same, with heat-bath candidates and heat-bath scores (no PT2 screen)
  - swap_cen2hb: same, ranked by CEN2 (2611.12672) over the heat-bath candidate pool
  - swap_pt2_cold: swap_pt2 again with fresh (cold) Davidson starts, for the timing contrast
and record error (mHa), solves, sum K^2, lookups and wall-clock seconds (warm-started solves).
Growth cost to B is recorded the same way, so matched-cost comparisons can be made later.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402


def job(args):
    mol, r, p, seed, checks = args
    from ritzrl.methods import start
    from ritzrl.heatbath import hb_candidates
    from ritzrl.v4 import refinement as R
    space, _, s0, _, _ = start(mol, r, p, seed)
    mha = lambda e: (e - space.e_fci) * 1000  # noqa: E731
    out = dict(mol=mol, r=r, p=p, seed=seed, e_fci=space.e_fci, rows=[])
    grow = {}
    for name in ("pt2", "hb"):
        L = R.Ledger()
        e, c, s = R.solve(space, s0, ledger=L)
        grow[name] = [L, e, c, s]
    for B in checks:
        row = dict(B=B)
        for name in ("pt2", "hb"):
            L, e, c, s = grow[name]
            while len(s) < B:
                t0 = time.perf_counter()
                if name == "pt2":
                    pool, sc, _, look = R.first_order(space, e, c, s)
                else:
                    pool, sc, _, cost = hb_candidates(space, c, s, k=8)
                    look = cost["lookups"]
                L.lookups += look
                L.score_sec += time.perf_counter() - t0
                e, c, s = R.solve(space, np.union1d(s, pool[np.argsort(-sc)[:min(10, B - len(s))]]),
                                  prev=(s, c), ledger=L)
            grow[name] = [L, e, c, s]
            row[name] = dict(err=mha(e), cost=L.as_dict())
            rules = [("keep_top", lambda: R.keep_top(space, e, c, s, ledger=L2)),
                     ("swap_pt2", lambda: R.swap(space, e, c, s, rank="pt2", ledger=L2)),
                     ("swap_hb", lambda: R.swap(space, e, c, s, rank="hb", ledger=L2)),
                     ("swap_cen2hb", lambda: R.swap(space, e, c, s, rank="cen2_hb", ledger=L2)),
                     ("swap_pt2_cold", lambda: R.swap(space, e, c, s, rank="pt2", warm=False, ledger=L2))]
            for rule, fn in rules:
                L2 = R.Ledger()
                e2, _, s2, log = fn()
                assert len(s2) == B
                row[f"{name}+{rule}"] = dict(err=mha(e2), cost=L2.as_dict(), log=log)
        out["rows"].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mol", default="N2")
    ap.add_argument("--rs", default="1.15,1.45,1.75,2.05,2.4")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--p", type=float, default=0.05)
    ap.add_argument("--checks", default="80,240")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    checks = [int(x) for x in a.checks.split(",")]
    jobs = [(a.mol, float(r), a.p, int(s), checks) for r in a.rs.split(",") for s in a.seeds.split(",")]
    res, t0 = [], time.time()
    with Pool(a.workers) as P:
        for x in P.imap_unordered(job, jobs, chunksize=1):
            res.append(x)
            last = x["rows"][-1]
            print(f"{len(res)}/{len(jobs)} r={x['r']} s={x['seed']} B={last['B']} "
                  + " ".join(f"{k}={v['err']:.2f}" for k, v in last.items() if k != "B"), flush=True)
            json.dump(dict(checks=checks, records=res), open(a.out, "w"))
    print(f"done {len(res)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
