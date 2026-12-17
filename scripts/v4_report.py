"""Turn results/v4/raw/*.json into the markdown tables of research/phase4_diagnostics.md.

Every number printed here is computed from the raw JSON; nothing is typed in by hand.
Usage: python scripts/v4_report.py results/v4/raw/grow_dev.json [--oracle results/v4/raw/oracle.json]
"""
import argparse
import json
from collections import defaultdict

import numpy as np

METHODS = ["pt2", "pt2_in_hbK", "pt2_in_hb32", "pt2_in_hb8", "hb"]


def load(path):
    with open(path) as f:
        return json.load(f)["records"]


def err_table(recs):
    by = defaultdict(list)  # (method, n) -> errs
    for x in recs:
        for n, _, err, _ in x["hist"]:
            by[(x["method"], n)].append(err)
    ns = sorted({n for (_, n) in by})
    ms = [m for m in METHODS if any((m, n) in by for n in ns)]
    out = ["| Strings | " + " | ".join(ms) + " | runs |", "|---" * (len(ms) + 2) + "|"]
    for n in ns:
        cells = [f"{np.mean(by[(m, n)]):.2f}" if by.get((m, n)) else "" for m in ms]
        out.append(f"| {n} | " + " | ".join(cells) + f" | {len(by.get(('pt2', n), []))} |")
    return "\n".join(out), by, ns


def decomposition(by, ns):
    out = ["| Strings | hb - PT2 (total) | candidate generation (PT2 in top-8 pool - PT2) | ranking (hb - PT2 in top-8 pool) | share from candidates |",
           "|---|---|---|---|---|"]
    for n in ns:
        if not all(by.get((m, n)) for m in ("pt2", "pt2_in_hb8", "hb")):
            continue
        p, p8, h = (np.mean(by[(m, n)]) for m in ("pt2", "pt2_in_hb8", "hb"))
        tot = h - p
        share = (p8 - p) / tot if abs(tot) > 1e-9 else float("nan")
        out.append(f"| {n} | {tot:.2f} | {p8 - p:.2f} | {h - p8:.2f} | {share:.0%} |")
    return "\n".join(out)


def per_bond(recs, n):
    by = defaultdict(list)
    for x in recs:
        for m, _, err, _ in x["hist"]:
            if m == n:
                by[(x["r"], x["method"])].append(err)
    rs = sorted({r for r, _ in by})
    ms = [m for m in METHODS if any((r, m) in by for r in rs)]
    out = [f"| Bond (Å) | " + " | ".join(ms) + " |", "|---" * (len(ms) + 1) + "|"]
    for r in rs:
        out.append(f"| {r} | " + " | ".join(f"{np.mean(by[(r, m)]):.2f}" for m in ms) + " |")
    return "\n".join(out)


def recall_table(recs, rsel=None):
    rows = defaultdict(lambda: defaultdict(list))
    for x in recs:
        if x["method"] != "pt2" or (rsel is not None and x["r"] != rsel):
            continue
        for n, rr in x["recall"].items():
            for key in ("k8", "k16", "k32", "kall"):
                for f, v in rr[key].items():
                    rows[(int(n), key)][f].append(v)
                rows[(int(n), key)]["n_outside"].append(rr["n_outside"])
    out = ["| Strings | Parents | Pool size | Outside strings | Lookups | PT2 energy share in pool | recall@10 | @20 | @50 | @100 |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for (n, key) in sorted(rows):
        d = rows[(n, key)]
        out.append(f"| {n} | {key[1:]} | {np.mean(d['pool']):.0f} | {np.mean(d['n_outside']):.0f} | {np.mean(d['lookups']):,.0f} | "
                   f"{np.mean(d['energy_share']):.1%} | {np.mean(d['recall@10']):.0%} | {np.mean(d['recall@20']):.0%} | "
                   f"{np.mean(d['recall@50']):.0%} | {np.mean(d['recall@100']):.0%} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grow")
    a = ap.parse_args()
    recs = load(a.grow)
    t, by, ns = err_table(recs)
    print("## Mean error vs FCI (mHa)\n")
    print(t)
    print("\n## Where the heat-bath loss comes from (mHa)\n")
    print(decomposition(by, ns))
    for n in (80, 240, 400):
        if any(n == h[0] for x in recs for h in x["hist"]):
            print(f"\n## Per bond at {n} strings (mHa)\n")
            print(per_bond(recs, n))
    print("\n## Heat-bath pool recall of the exhaustive PT2 ranking (all bonds)\n")
    print(recall_table(recs))
    rs = sorted({x["r"] for x in recs})
    print(f"\n## Same, {rs[-1]} Å only\n")
    print(recall_table(recs, rs[-1]))


if __name__ == "__main__":
    main()
