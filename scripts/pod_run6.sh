#!/bin/bash
# Pod job, version 6: zero-shot transfer of the FROZEN Amendment 3 rl3 checkpoint (downloaded from
# the HF model repo, no retraining) to two non-N2 systems with exact FCI references:
#   C2H4 torsion 0-90 deg (90 deg = twisted diradical), 6-31G, frontier CAS(12e,12o)
#   formamide C-N twist 0-90 deg (peptide-bond rotation), 6-31G, frontier CAS(10e,12o)
# against heat-bath CI (equal screening cost), PT2, classical SCI and plain SQD. HF push per stage.
set -x
cd /workspace 2>/dev/null || cd /root
git clone --depth 1 -b ${BRANCH:-main} https://github.com/AdarshJ173/ritzrl-sqd && cd ritzrl-sqd
git log -1 --format=%H
pip install -q 'pyscf==2.*' ffsim huggingface_hub 2>&1 | tail -2
push() {  # never prints the token
  [ -n "${HF_TOKEN:+set}" ] || { echo 'push: no HF_TOKEN, log dump only'; return; }
  python - "$1" <<'PY'
import sys
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='out', repo_id='AAJ007/ritzrl-sqd-benchmarks', repo_type='dataset',
                      path_in_repo='runs/rtx5090-2026-12-17-zeroshot', commit_message='zero-shot: ' + sys.argv[1])
print('push ok:', sys.argv[1], flush=True)
PY
}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p out/rl3_frozen
NP=$(python -c 'import os;print(len(os.sched_getaffinity(0)))')
python - <<'PY'
import shutil
from huggingface_hub import hf_hub_download
p = hf_hub_download('AAJ007/ritzrl-sqd-selector', 'amendment3_rl3/model.pt')
shutil.copy(p, 'out/rl3_frozen/model.pt'); print('rl3 checkpoint fetched', flush=True)
PY
sha256sum out/rl3_frozen/model.pt
export RL3_CKPT=out/rl3_frozen/model.pt
python scripts/run_matrix.py --mol C2H4 --rs 0,30,60,75,90 --noise 0.02,0.05 --seeds 0,1,2 \
  --methods hb,rl3,pt2,sci,more_shots --workers $NP --out out/zs_c2h4.json
python scripts/a3_verdict.py out/zs_c2h4.json
push c2h4
python scripts/run_matrix.py --mol FORMAMIDE --rs 0,30,60,90 --noise 0.02,0.05 --seeds 0,1,2 \
  --methods hb,rl3,pt2,sci,more_shots --workers $NP --out out/zs_formamide.json
python scripts/a3_verdict.py out/zs_formamide.json
push formamide
echo "ALL_DONE"
sleep infinity
