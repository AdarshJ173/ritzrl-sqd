#!/bin/bash
# Phase 6 locked run + Phase 7 classical-orbital control. Stage "dev" or "confirm".
set -x
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${W:-$(nproc)}
if [ "$1" = dev ]; then
  O=results/v7/dev; mkdir -p $O
  python scripts/v6_sampler.py build --out-dir data/v7dev --bonds 1.10 1.95 2.70
  python scripts/v7_classical_no.py --data-dir data/v7dev --out $O/classical.json --draws 2000 2001 2002 --workers $W
  RITZRL_SPIN_SHIFT=0.5 python scripts/v7_classical_no.py --data-dir data/v7dev --out $O/classical_singlet.json --draws 2000 2001 2002 --workers $W
  echo DEV_DONE
  exit
fi
O=results/v6/confirm; mkdir -p $O data/v6c
python -c "import pyscf, ffsim, numpy, qiskit_addon_sqd; print('@@VERS', pyscf.__version__, ffsim.__version__, numpy.__version__)"
git log -1 --format=%H
for r in 1.05 1.35 1.65 2.00 2.35 2.90; do
  OMP_NUM_THREADS=$((W/6>0?W/6:1)) python scripts/v6_sampler.py build --out-dir data/v6c --bonds $r > $O/build_$r.log 2>&1 &
done
wait; cat $O/build_*.log
sha256sum data/v6c/*.pkl | tee $O/data_sha256.txt
S="lucj lucj_asym fci0 uniform hfsd"; D="3000 3001 3002 3003 3004"
python scripts/v6_sampler.py run --data-dir data/v6c --out $O/grid.json --draws $D --workers $W --starts $S > $O/grid.log 2>&1
RITZRL_SPIN_SHIFT=0.5 python scripts/v6_sampler.py run --data-dir data/v6c --out $O/grid_singlet.json --draws $D --workers $W --starts $S > $O/grid_singlet.log 2>&1
python scripts/v7_classical_no.py --data-dir data/v6c --out $O/classical.json --draws $D --workers $W > $O/classical.log 2>&1
RITZRL_SPIN_SHIFT=0.5 python scripts/v7_classical_no.py --data-dir data/v6c --out $O/classical_singlet.json --draws $D --workers $W > $O/classical_singlet.log 2>&1
for r in 1.05 1.35 1.65 2.00 2.35 2.90; do
  python scripts/v6_external.py --data-dir data/v6c --bond $r --out $O/external_$r.json --draws $D > $O/external_$r.log 2>&1 &
done
wait; cat $O/external_*.log
# H8/H9: the same locked set in the L1 pi gauge
python scripts/v7_fixgauge.py data/v6c data/v6c_l1 | tee $O/fixgauge.log
python scripts/v6_sampler.py run --data-dir data/v6c_l1 --out $O/grid_l1.json --draws $D --workers $W --starts lucj hfsd > $O/grid_l1.log 2>&1
RITZRL_SPIN_SHIFT=0.5 python scripts/v6_sampler.py run --data-dir data/v6c_l1 --out $O/grid_l1_singlet.json --draws $D --workers $W --starts lucj hfsd > $O/grid_l1_singlet.log 2>&1
python scripts/v7_verdict.py $O | tee $O/verdicts.txt
echo V7_DONE
