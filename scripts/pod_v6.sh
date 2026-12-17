#!/bin/bash
# Pod job v6: Phase 6 confirmatory run (PREREGISTRATION_V6.md part 2), run once on the RTX 5090 pod (48 vCPU).
#  1. build the locked set (6 N2 bonds; 6 builds in parallel, 8 threads each; robust 3-root FCI reference)
#  2. sampler-ceiling grid, unconstrained and singlet-targeted (penalty 0.5 Eh), 5 starts x 6 bonds x 5 draws
#  3. external baselines: qiskit-addon-sqd 0.15.0 and PySCF selected CI
# Results go to the HF dataset under runs/rtx5090-2026-12-17-v6 after each stage.
set -x
cd /workspace 2>/dev/null || cd /root
rm -rf ritzrl-sqd && git clone --depth 1 -b ${BRANCH:-phase6} https://github.com/AdarshJ173/ritzrl-sqd && cd ritzrl-sqd
git log -1 --format=%H
pip install -q 'pyscf==2.*' ffsim huggingface_hub qiskit-addon-sqd==0.15.0 2>&1 | tail -2
push() {  # never prints the token
  [ -n "${HF_TOKEN:+set}" ] || { echo 'push: no HF_TOKEN'; return; }
  python - "$1" <<'PY'
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='results/v6/confirm', repo_id='AAJ007/ritzrl-sqd-benchmarks', repo_type='dataset',
                      path_in_repo='runs/rtx5090-2026-12-17-v6', commit_message='v6: ' + sys.argv[1])
print('push ok:', sys.argv[1], flush=True)
PY
}
O=results/v6/confirm; mkdir -p $O data/v6c
python -c "import pyscf, ffsim, numpy, qiskit_addon_sqd; print('@@VERS', pyscf.__version__, ffsim.__version__, numpy.__version__)"
for r in 1.05 1.35 1.65 2.00 2.35 2.90; do
  OMP_NUM_THREADS=8 python scripts/v6_sampler.py build --out-dir data/v6c --bonds $r > $O/build_$r.log 2>&1 &
done
wait; cat $O/build_*.log
sha256sum data/v6c/*.pkl > $O/data_sha256.txt; cat $O/data_sha256.txt
push build
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
S="lucj lucj_asym fci0 uniform hfsd"; D="3000 3001 3002 3003 3004"
python scripts/v6_sampler.py run --data-dir data/v6c --out $O/grid.json --draws $D --workers 18 --starts $S > $O/grid.log 2>&1 &
RITZRL_SPIN_SHIFT=0.5 python scripts/v6_sampler.py run --data-dir data/v6c --out $O/grid_singlet.json --draws $D --workers 22 --starts $S > $O/grid_singlet.log 2>&1 &
for r in 1.05 1.35 1.65 2.00 2.35 2.90; do
  OMP_NUM_THREADS=1 python scripts/v6_external.py --data-dir data/v6c --bond $r --out $O/external_$r.json --draws $D > $O/external_$r.log 2>&1 &
done
while [ $(jobs -r | wc -l) -gt 0 ]; do sleep 120; grep -c '^[0-9]' $O/grid.log $O/grid_singlet.log; push progress; done
tail -3 $O/grid.log $O/grid_singlet.log; cat $O/external_*.log
push final
echo V6_DONE
