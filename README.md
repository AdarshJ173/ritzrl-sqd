# RitzRL-SQD

**[GitHub](https://github.com/AdarshJ173/ritzrl-sqd)** · **[Live explorer](https://adarshj173.github.io/ritzrl-sqd/)** · **[Paper](https://adarshj173.github.io/ritzrl-sqd/paper/)** · **[Model](https://huggingface.co/AAJ007/ritzrl-sqd-selector)** · **[Benchmark data](https://huggingface.co/datasets/AAJ007/ritzrl-sqd-benchmarks)** · **[Space](https://huggingface.co/spaces/AAJ007/ritzrl-sqd)**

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
| 3 (Amendment 3) | A PT2-free learned proposer beats equal-cost heat-bath CI by ≥0.1 mHa and stays within 0.5 mHa of PT2, on ≥4/5 held-out bonds | **Failed**: beats heat-bath on 2/5 bonds, within 0.5 mHa of PT2 on 1/5; 5-bond mean 14.93 vs 13.87 mHa; 4.6 mHa worse at 2.4 Å, past the training range |

A headroom check ([results/headroom.md](results/headroom.md)) found that at 12 orbitals and 80 strings even an exact-FCI oracle lands within 0.3 mHa of PT2, so the open question is cost: how close a learned proposer gets to PT2 without screening the whole determinant space.

## Main finding: heat-bath CI already captures the screening saving

Mean error over the 5 held-out N₂ bonds at 5% readout noise, 5 seeds, against exact FCI (mHa), with determinants screened per run:

| Strings per spin | Heat-bath CI | RitzRL rl3 (learned, PT2-free) | PT2 (full screening) | Plain SQD |
|---|---|---|---|---|
| 80 | 13.87 | 14.93 | 12.60 | 22.16 |
| 120 | 8.23 | 8.22 | 6.78 | 14.09 |
| 160 | 5.03 | 5.06 | 4.18 | 10.64 |
| 240 | 2.70 | 2.56 | 1.81 | 8.14 |
| Screened at 240 | 319,200 | 319,200 | 12,545,280 | none |

![Mean error against strings kept](docs/assets/readme/budget.svg)

![Mean error against determinants screened](docs/assets/readme/cost.svg)

Heat-bath selection screens about 2.5% as many determinants as PT2 and stays within 1 to 2 mHa of it. The learned proposer matches heat-bath at equal cost but does not reliably beat it. Interactive version: [Benchmarks](https://adarshj173.github.io/ritzrl-sqd/benchmarks/).

## Beyond the training set

These runs reuse the frozen rl3 weights without retraining. They are observations, not pre-registered tests.

**N₂ in 16 orbitals**, CAS(10e,16o), about 19 million determinants, 80 strings, 5% noise, 3 seeds (mHa vs FCI):

| r (Å) | Heat-bath CI | rl3 | PT2 |
|---|---|---|---|
| 1.15 | 23.32 | 22.22 | 20.15 |
| 1.75 | 52.03 | 51.31 | 47.51 |
| 2.4 | 81.95 | 140.23 | 73.78 |

Heat-bath screens 149,600 determinants per run against PT2's 76,317,696 (0.2%) and is 3 to 8 mHa behind. rl3 breaks down at 2.4 Å.

**Zero-shot torsions** (6-31G frontier active spaces, exact FCI references, 5% noise, 3 seeds):

![Zero-shot ethylene and formamide torsions](docs/assets/readme/zeroshot.svg)

Heat-bath CI is never more than 0.29 mHa behind PT2 on either molecule, so there is no gap for a learned proposer to close. rl3 beats heat-bath by at least 0.1 mHa at 1 of 9 angles (ethylene, 75°).

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_matrix.py --mol N2 --rs 1.15,1.45,1.75,2.05,2.4 --noise 0.05 --seeds 0,1,2,3,4 \
  --methods hb,pt2,sci,more_shots --out results/my_run.json
python scripts/a3_verdict.py results/my_run.json
```

To serve the explorer plus a read-only JSON API over every raw run (standard-library Python, port 7860):

```bash
docker build -t ritzrl-sqd space && docker run -p 7860:7860 ritzrl-sqd
# then: curl "localhost:7860/api/compare?file=a3_n2_80&a=hb&b=rl3&p=0.05"
```

To check that every number in this README and the Hugging Face cards comes from the raw runs, and to test the API:

```bash
python scripts/check_published.py
python -m pytest -q tests/test_space_server.py tests/test_published_numbers.py
```

## Prior work this builds on

GRPO on SQD subspace energy, per molecule (IBM, [arXiv 2612.18880](https://arxiv.org/abs/2612.18880)); transferable generative SQD trained by likelihood ([arXiv 2611.16080](https://arxiv.org/abs/2611.16080)); heat-bath CI (Holmes, Tubman and Umrigar, 2016). This repository does not claim those ideas.
