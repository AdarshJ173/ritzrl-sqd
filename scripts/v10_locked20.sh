#!/bin/bash
# The 20-orbital size check (S7), once, only after the primary run has finished and been backed up.
set -e
grep -q "primary finished" results/v10/locked_started || { echo "primary run not finished"; exit 1; }
[ -e results/v10/locked20_started ] && { echo "already started once"; exit 1; }
echo "$(date -u)" > results/v10/locked20_started
MODELS="results/v10/s2/model.pt results/v10/s2_seed1/model.pt results/v10/s2_seed2/model.pt"
RIVALS='[["lbfgs01",{"floor":0.01}],["lbfgs01s",{"floor":0.01,"max_kappa":0.1}],["lbfgs03",{"floor":0.03}],["lbfgs2",{"floor":0.2}]]'
SAFE='[["safe01",{"floor":0.01,"radius":0.1,"uphill":"back"}],["safe03",{"floor":0.03,"radius":0.3}],["safe01w",{"floor":0.01,"radius":0.3,"uphill":"back"}]]'
run() { python -W ignore scripts/v10_test.py --models $MODELS --rivals "$RIVALS" --safe "$SAFE" "$@"; }
for i in 0; do run --data data/v9/test20.pkl --shard $i/1 --M 3 6 --extra 0 --out results/v10/locked_20.$i.json > /tmp/locked20.$i.log 2>&1 & done; wait
python scripts/v10_verdict.py --test 'results/v10/locked_test.*.json' --qstart 'results/v10/locked_qstart.*.json' --big 'results/v10/locked_20.*.json' --out results/v10/verdict.json | tee results/v10/verdict.txt
echo "finished $(date -u)" >> results/v10/locked_started
