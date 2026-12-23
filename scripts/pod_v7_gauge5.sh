#!/bin/bash
# Exploratory: Phase 5 N2 bonds (already inspected) in PySCF's pi gauge vs the L1 gauge.
cd "$(dirname "$0")/.."
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/v7/gauge5; mkdir -p $O data/v5r
for r in 1.22 1.52 1.82 2.12 2.48 3.20; do
  OMP_NUM_THREADS=4 python scripts/v6_sampler.py build --out-dir data/v5r --bonds $r > $O/build_$r.log 2>&1 &
done
wait; cat $O/build_*.log
export OMP_NUM_THREADS=1
python scripts/v7_fixgauge.py data/v5r data/v5r_l1 | tee $O/fixgauge.log
for g in v5r v5r_l1; do
  python scripts/v6_sampler.py run --data-dir data/$g --out $O/$g.json --draws 1000 1001 1002 1003 1004 --starts lucj hfsd --workers 24 > $O/$g.log 2>&1
done
python - <<'PY'
import json, numpy as np
for g in ("v5r", "v5r_l1"):
    d = json.load(open(f"results/v7/gauge5/{g}.json"))
    for st in ("lucj", "hfsd"):
        for p in ("pt2", "no+hb+asci"):
            print("G5", g, st, p, [round(float(np.mean([x["m"][p][B]["err"] for x in d if x["start"] == st])), 3) for B in ("80", "160", "240")])
    bonds = sorted({x["r"] for x in d})
    print("G5", g, "NO-PT2 @240 lucj per bond", [round(float(np.mean([x["m"]["no+hb+asci"]["240"]["err"] - x["m"]["pt2"]["240"]["err"] for x in d if x["start"] == "lucj" and x["r"] == r])), 3) for r in bonds])
PY
echo G5_DONE
