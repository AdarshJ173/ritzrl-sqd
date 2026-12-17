"""Bake the Amendment 3 results into docs/data/bench.json for /benchmarks/.

Inputs are run_matrix.py files with per-run cost records. For every file and method:
seed-mean final error per geometry (mHa), its standard error, the final string count,
and mean screening cost per run (matrix-element lookups or determinants screened, and
selection wall-clock seconds). Nothing is interpolated; missing values are null."""
import json, glob, argparse, os
import numpy as np

LABELS = {"hb": "Heat-bath CI (equal cost)", "rl3": "RitzRL rl3 (PT2-free, learned)", "pt2": "PT2 acquisition (full screening)",
          "sci": "Classical selected CI", "more_shots": "Plain SQD"}


def summarise(path):
    d = json.load(open(path))
    recs = [x for x in d["records"] if "error" not in x]
    rs = sorted({x["r"] for x in recs}); ps = sorted({x["p"] for x in recs if x["p"] is not None})
    ms = [m for m in LABELS if any(x["method"] == m for x in recs)]
    out = dict(file=os.path.basename(path), mol=recs[0]["mol"], rs=rs, noise=ps, methods=ms, n_failed=len(d["records"]) - len(recs),
               refs={str(x["r"]): x for x in d.get("refs", [])}, data={})
    for p in ps:
        P = str(p); out["data"][P] = {}
        for m in ms:
            rows = []
            for r in rs:
                xs = [x for x in recs if x["method"] == m and x["r"] == r and (x["p"] == p or x["p"] is None)]
                if not xs:
                    rows.append(None); continue
                e = np.array([x["traj"][-1][2] for x in xs])
                c = [x.get("cost") or {} for x in xs]
                rows.append(dict(err=float(e.mean()), se=float(e.std(ddof=1) / np.sqrt(len(e))) if len(e) > 1 else 0.0, n=len(e),
                                 strings=int(xs[0]["traj"][-1][0]), sec=float(np.mean([x["sec"] for x in xs])),
                                 lookups=float(np.mean([y.get("lookups", 0) for y in c])),
                                 select_sec=float(np.mean([y.get("select_sec", 0) for y in c])),
                                 traj=[float(np.mean([x["traj"][i][2] for x in xs])) for i in range(min(len(x["traj"]) for x in xs))]))
            out["data"][P][m] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", default="results/a3_*.json,results/zs_*.json")
    ap.add_argument("--out", default="docs/data/bench.json")
    a = ap.parse_args()
    files = sorted({f for g in a.files.split(",") for f in glob.glob(g)})
    json.dump(dict(labels=LABELS, runs=[summarise(f) for f in files]), open(a.out, "w"), separators=(",", ":"))
    print("wrote", a.out, files)


if __name__ == "__main__":
    main()
