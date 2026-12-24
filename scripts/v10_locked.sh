#!/bin/bash
# The locked run of PREREGISTRATION_V9.md, once. Refuses to start while the registration still lacks weight checksums or is not committed.
set -e
grep -q SHA_TABLE PREREGISTRATION_V9.md && { echo "registration has no checksums"; exit 1; }
[ -z "$(git status --porcelain PREREGISTRATION_V9.md scripts ritzrl)" ] || { echo "uncommitted changes"; exit 1; }
[ -e results/v10/locked_started ] && { echo "already started once"; exit 1; }
MODELS="results/v10/s2/model.pt results/v10/s2_seed1/model.pt results/v10/s2_seed2/model.pt"
for m in $MODELS; do grep -q "$(sha256sum $m | cut -c1-64)" PREREGISTRATION_V9.md || { echo "checksum mismatch $m"; exit 1; }; done
echo "$(git rev-parse HEAD) $(date -u)" > results/v10/locked_started
RIVALS='[["lbfgs01",{"floor":0.01}],["lbfgs01s",{"floor":0.01,"max_kappa":0.1}],["lbfgs03",{"floor":0.03}],["lbfgs2",{"floor":0.2}]]'
SAFE='[["safe01",{"floor":0.01,"radius":0.1,"uphill":"back"}],["safe03",{"floor":0.03,"radius":0.3}],["safe01w",{"floor":0.01,"radius":0.3,"uphill":"back"}]]'
run() { python -W ignore scripts/v10_test.py --models $MODELS --rivals "$RIVALS" --safe "$SAFE" "$@"; }
python -W ignore scripts/v9_data.py build --part test --norb 16 --scales 1.0 1.4 --out data/v9/test16.pkl --workers 32 | tee results/v10/locked_build.txt &
python -W ignore scripts/v10_qstart.py --part test --norb 16 --scales 1.0 1.4 --out data/v9/qstart_test16.pkl --workers 24 | tee results/v10/locked_qbuild.txt &
python -W ignore scripts/v9_data.py build --part test --norb 20 --scales 1.0 1.4 --out data/v9/test20.pkl --workers 32 | tee results/v10/locked_build20.txt &
wait
for i in 0 1 2 3 4 5; do run --data data/v9/test16.pkl --shard $i/6 --out results/v10/locked_test.$i.json > /tmp/locked.$i.log 2>&1 & done; wait
for i in 0 1 2 3 4 5; do run --data data/v9/qstart_test16.pkl --shard $i/6 --M 3 6 --extra 0 --out results/v10/locked_qstart.$i.json > /tmp/lockedq.$i.log 2>&1 & done; wait
python scripts/v10_verdict.py --test 'results/v10/locked_test.*.json' --qstart 'results/v10/locked_qstart.*.json' --out results/v10/verdict.json | tee results/v10/verdict.txt
echo "primary finished $(date -u)" >> results/v10/locked_started
for i in 0 1; do run --data data/v9/test20.pkl --shard $i/2 --M 3 6 --extra 0 --out results/v10/locked_20.$i.json > /tmp/locked20.$i.log 2>&1 & done; wait
python scripts/v10_verdict.py --test 'results/v10/locked_test.*.json' --qstart 'results/v10/locked_qstart.*.json' --big 'results/v10/locked_20.*.json' --out results/v10/verdict.json | tee results/v10/verdict.txt
echo "finished $(date -u)" >> results/v10/locked_started
