# RitzRL-SQD

**[Live explorer](https://adarshj173.github.io/ritzrl-sqd/)** · **[Model](https://huggingface.co/AAJ007/ritzrl-sqd-selector)** · **[Benchmark data](https://huggingface.co/datasets/AAJ007/ritzrl-sqd-benchmarks)** · **[Space](https://huggingface.co/spaces/AAJ007/ritzrl-sqd)**

Which electron configurations should sample-based quantum diagonalization (SQD) keep? This repository is a noise-controlled benchmark of that choice, checked against exact full configuration interaction (FCI) at every geometry, and a test of whether a reinforcement-learned proposer can replace exhaustive perturbative screening.

## What is measured

- **N₂ bond breaking**, cc-pVDZ, CAS(10e,12o): 792 strings per spin, 627,264 determinants, 14 bond lengths from 0.9 to 3.0 Å, exact FCI at each.
- **H₂O**, 6-31G, CAS(8e,10o), 6 geometries, exact FCI.
- Noisy quantum samples from an LUCJ circuit (CCSD amplitudes, ffsim), 20,000 shots, bit-flip readout noise 0 to 5%, 5 seeds.
- Every method ends with the same 80 strings per spin; bond lengths 1.15, 1.45, 1.75, 2.05 and 2.4 Å are never used for training.

## Pre-registered tests

Each test is in [PREREGISTRATION.md](PREREGISTRATION.md), committed before the method it tests was evaluated.

| Test | Claim tested | Result |
|---|---|---|
| 1 | A frozen GRU generator beats plain SQD and simple heuristics on held-out bonds | **Failed** |
| 2 | A frozen GRPO selector beats PT2 acquisition and classical selected CI on ≥4/5 held-out bonds | **Failed**: it picks the same strings as PT2 (paired differences 0.000 to 0.28 mHa) |
| 3 (Amendment 3) | A PT2-free learned proposer beats equal-cost heat-bath CI by ≥0.1 mHa and stays within 0.5 mHa of PT2, on ≥4/5 held-out bonds | Running |

A headroom check ([results/headroom.md](results/headroom.md)) found that at 12 orbitals and 80 strings even an exact-FCI oracle lands within 0.3 mHa of PT2, so the open question is cost: how close a learned proposer gets to PT2 without screening the whole determinant space.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_matrix.py --mol N2 --rs 1.15,1.45,1.75,2.05,2.4 --noise 0.05 --seeds 0,1,2,3,4 \
  --methods hb,pt2,sci,more_shots --out results/my_run.json
python scripts/a3_verdict.py results/my_run.json
```

## Prior work this builds on

GRPO on SQD subspace energy, per molecule (IBM, [arXiv 2612.18880](https://arxiv.org/abs/2612.18880)); transferable generative SQD trained by likelihood ([arXiv 2611.16080](https://arxiv.org/abs/2611.16080)); heat-bath CI (Holmes, Tubman and Umrigar, 2016). This repository does not claim those ideas.
