"""Recheck every FCI reference that a published number is measured against.

The Phase 5 reference at N2 3.20 A came from one Davidson root that stalled in a spin-mixed vector, so it sat
above the true ground state. This script rebuilds each published geometry, solves with robust_fci (several roots,
conv_tol 1e-12, lowest root must be a singlet) and reports stored minus robust in mHa. A positive number means
every published error at that geometry is too small by that amount.
  python scripts/audit_references.py --out results/reference_audit.json --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
MATRICES = ("matrix_n2", "a3_n2_80", "a3_n2_16", "zs_c2h4", "zs_formamide", "matrix_h2o")


def published():
    """{(molecule, geometry): (stored E_FCI, source file)} for Tests 1-3 and Test 5."""
    out = {}
    for name in MATRICES:
        d = json.loads((ROOT / "results" / f"{name}.json").read_text())
        mol = d["records"][0]["mol"]
        for ref in d["refs"]:
            out.setdefault((mol, ref["r"]), (ref["e_fci"], f"results/{name}.json"))
    for key, v in json.loads((ROOT / "data/v5c/manifest.json").read_text()).items():
        mol, r = key.removesuffix(".pkl").split("_")
        out[(mol, float(r))] = (v["e_fci"], "data/v5c/manifest.json")
    return out


def job(args):
    (mol, r), (stored, src) = args
    from ritzrl.chem import MOLECULES, build
    MOLECULES.setdefault("HF", (lambda d: f"H 0 0 0; F 0 0 {d}", "cc-pvdz", 8, 12))  # as scripts/v5_confirm.py
    MOLECULES.setdefault("CO", (lambda d: f"C 0 0 0; O 0 0 {d}", "cc-pvdz", 10, 12))
    from v6_sampler import robust_fci
    sp = build(mol, r)
    fresh = sp.e_fci
    sp.e_fci = float("inf")  # robust_fci takes min() with e_fci; keep the solve independent of build's root
    try:
        e, _, s2 = robust_fci(sp)
    except RuntimeError as err:
        return dict(mol=mol, r=r, source=src, stored=stored, rebuilt=fresh, failed=str(err))
    return dict(mol=mol, r=r, source=src, stored=stored, rebuilt=fresh, robust=e, s2=s2,
                stored_minus_robust_mha=round((stored - e) * 1000, 6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip", nargs="*", default=[], help="molecules to leave out, e.g. N2_16")
    ap.add_argument("--only", nargs="*", default=[], help="audit just these molecules")
    a = ap.parse_args()
    todo = [x for x in published().items() if x[0][0] not in a.skip and (not a.only or x[0][0] in a.only)]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for x in ex.map(job, todo):
            rows.append(x)
            Path(a.out).write_text(json.dumps(rows, indent=1))
            print(x["mol"], x["r"], x.get("stored_minus_robust_mha", x.get("failed")), flush=True)


if __name__ == "__main__":
    main()
