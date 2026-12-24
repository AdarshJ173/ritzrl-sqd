#!/bin/bash
# RunPod session, 2026-12-24. Order: setup, smoke test on a development bond, the locked Phase 6+7 run (once, from
# the frozen scripts/pod_v7.sh), the reference audit, then Phase 8 development runs. Every stage writes a marker in
# $LOG, and results go to the Hugging Face dataset every two minutes.
#   W=36 bash scripts/pod_2026_12_24.sh
cd "$(dirname "$0")/.."
W=${W:?set W to the vCPU count}
LOG=/root/session; mkdir -p $LOG
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mark() { echo "$(date -u +%H:%M:%S) $*" | tee -a $LOG/stages.txt; }

backup() {  # never prints the token
  [ -n "${HF_TOKEN:+set}" ] || return 0
  python - >> $LOG/backup.log 2>&1 <<'PY'
from pathlib import Path
from huggingface_hub import HfApi
for folder in ("results/v6/confirm", "results/v8", "results/audit"):
    if Path(folder).exists():
        HfApi().upload_folder(folder_path=folder, repo_id="AAJ007/ritzrl-sqd-benchmarks", repo_type="dataset",
                              path_in_repo=f"runs/rtx5090-2026-12-24/{folder.split('results/')[1]}",
                              commit_message="pod backup 2026-12-24")
        print("ok", folder, flush=True)
PY
}

mark setup
pip install -q pyscf ffsim qiskit-addon-sqd==0.15.0 huggingface_hub matplotlib pytest > $LOG/pip.log 2>&1 || { mark PIP_FAILED; exit 1; }
python -W ignore -c "import pyscf, ffsim, qiskit_addon_sqd; from importlib.metadata import version as v; print({p: v(p) for p in ('pyscf', 'ffsim', 'numpy', 'scipy', 'qiskit-addon-sqd')})" > $LOG/versions.txt 2>&1 || { mark IMPORT_FAILED; exit 1; }

mark smoke
S=/tmp/smoke; rm -rf /tmp/smoke; mkdir -p $S
OMP_NUM_THREADS=8 python scripts/v6_sampler.py build --out-dir $S/d --bonds 1.10 > $S/build.log 2>&1 || { mark SMOKE_BUILD_FAILED; exit 1; }
python scripts/v7_fixgauge.py $S/d $S/d_l1 > $S/fix.log 2>&1 &
python scripts/v6_sampler.py run --data-dir $S/d --out $S/grid.json --draws 2000 --workers 5 --starts lucj lucj_asym fci0 uniform hfsd > $S/grid.log 2>&1 &
RITZRL_SPIN_SHIFT=0.5 python scripts/v6_sampler.py run --data-dir $S/d --out $S/grid_s.json --draws 2000 --workers 5 --starts lucj hfsd > $S/grid_s.log 2>&1 &
python scripts/v7_classical_no.py --data-dir $S/d --out $S/classical.json --draws 2000 --workers 4 > $S/classical.log 2>&1 &
python scripts/v6_external.py --data-dir $S/d --bond 1.10 --out $S/external.json --draws 2000 > $S/external.log 2>&1 &
wait
for f in grid.json grid_s.json classical.json external.json d_l1/N2_1.100.pkl; do
  [ -s $S/$f ] || { mark "SMOKE_FAILED $f"; exit 1; }
done
grep -l Traceback $S/*.log && { mark SMOKE_TRACEBACK; exit 1; }
mark smoke_ok
[ "$STOP_AFTER" = smoke ] && exit 0

( while true; do sleep 120; backup; done ) & BK=$!
if [ ! -e $LOG/locked_done ]; then
  mark "locked run from $(git log -1 --format=%h), W=$W"
  W=$W bash scripts/pod_v7.sh confirm > $LOG/locked.log 2>&1
  touch $LOG/locked_done
  mark locked_done
fi

mark audit
mkdir -p results/audit
python scripts/audit_references.py --out results/audit/references.json --workers $W --skip N2_16 > $LOG/audit.log 2>&1
mark audit_done
OMP_NUM_THREADS=$((W / 3)) python scripts/audit_references.py --out results/audit/references_n2_16.json --workers 3 --only N2_16 > $LOG/audit16.log 2>&1 &
A16=$!

mark v8_dev
G="N2:1.10 N2:1.95 N2:2.70 CO:1.128 CO:1.692"
mkdir -p results/v8
python scripts/v8_gauge.py build --out-dir data/v8dev --geoms $G --workers 5 > results/v8/dev_build.log 2>&1
wait $A16; mark audit16_done
python scripts/v8_gauge.py run --data-dir data/v8dev --out results/v8/dev.json --rand 0 1 2 3 4 5 6 7 --draws 2000 2001 2002 2003 2004 --workers $W > results/v8/dev.log 2>&1
mark v8_dev_done
kill $BK; backup; mark backed_up
