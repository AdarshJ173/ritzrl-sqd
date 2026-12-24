# Phase 9 results: one frozen, energy-trained model on 32 molecules it never saw

Registration: `PREREGISTRATION_V9.md`, sealed at commit 8beea53 (2026-12-24 06:35:56 UTC). The locked run began at 06:36:00 and the primary verdict was printed at 06:45:45.
All energies are computed classically, on public W4-11 geometries. The quantum start in S5 is simulated; no quantum hardware was used in this phase.

## Verdict: both primary tests passed
Difference in energy, model minus rival, in mHa. Negative favours the model. The model value is the mean of three training seeds.
"Best rival" is the classical optimiser with the lowest mean on these same cases, chosen after the fact. "Best rival of each case" is stricter: the best of seven optimisers for every single case.
Bars: mean at most -0.10, at least 70% wins, 95% interval below zero.

| test | mean | 95% interval | median | worst case | wins | best rival | against the best rival of each case | verdict |
|---|---|---|---|---|---|---|---|---|
| **P1, 3 solves** | -0.298 | -0.391 to -0.213 | -0.216 | +0.376 | 60/64 | safe03:3 | -0.209, 57/64 | pass |
| **P2, 6 solves** | -0.171 | -0.238 to -0.109 | -0.089 | +0.478 | 56/64 | safe01w:6 | -0.115, 52/64 | pass |
| S1, 1 solve | -0.367 | -0.484 to -0.259 | -0.237 | +0.281 | 58/64 | lbfgs01:1 | -0.235, 57/64 | pass |
| S1, 2 solves | -0.306 | -0.397 to -0.223 | -0.223 | +0.158 | 60/64 | safe03:2 | -0.192, 56/64 | pass |
| S2, family A, 3 solves | -0.310 | -0.426 to -0.204 | -0.235 | +0.376 | 34/36 | safe03:3 | -0.194, 33/36 | pass |
| S2, family A, 6 solves | -0.192 | -0.276 to -0.110 | -0.089 | +0.478 | 32/36 | safe01w:6 | -0.123, 29/36 | pass |
| S2, family B, 3 solves | -0.283 | -0.440 to -0.154 | -0.199 | +0.170 | 26/28 | safe03:3 | -0.229, 24/28 | pass |
| S2, family B, 6 solves | -0.145 | -0.259 to -0.055 | -0.089 | +0.213 | 24/28 | safe01w:6 | -0.103, 23/28 | pass |
| S3, seed 0, 3 solves | -0.297 | -0.387 to -0.212 | -0.211 | +0.476 | 61/64 | safe03:3 | -0.207, 56/64 | pass |
| S3, seed 0, 6 solves | -0.182 | -0.255 to -0.113 | -0.096 | +0.717 | 54/64 | safe01w:6 | -0.125, 52/64 | pass |
| S3, seed 1, 3 solves | -0.313 | -0.412 to -0.224 | -0.206 | +0.163 | 60/64 | safe03:3 | -0.223, 57/64 | pass |
| S3, seed 1, 6 solves | -0.193 | -0.262 to -0.130 | -0.084 | +0.199 | 57/64 | safe01w:6 | -0.136, 54/64 | pass |
| S3, seed 2, 3 solves | -0.285 | -0.378 to -0.198 | -0.212 | +0.595 | 60/64 | safe03:3 | -0.196, 56/64 | pass |
| S3, seed 2, 6 solves | -0.139 | -0.206 to -0.075 | -0.063 | +0.877 | 50/64 | safe01w:6 | -0.082, 48/64 | pass |
| S5, simulated quantum start, 3 solves | -0.289 | -0.380 to -0.208 | -0.205 | +0.376 | 60/64 | safe03:3 | -0.190, 56/64 | pass |
| S5, simulated quantum start, 6 solves | -0.166 | -0.242 to -0.097 | -0.079 | +0.478 | 54/64 | safe01w:6 | -0.091, 49/64 | pass |
| published shape, 3 solves (not a registered test) | -0.211 | -0.276 to -0.153 | -0.179 | +0.040 | 30/32 | safe03:3 | -0.154, 30/32 | pass |
| published shape, 6 solves (not a registered test) | -0.129 | -0.214 to -0.067 | -0.070 | +0.103 | 28/32 | safe03:6 | -0.102, 27/32 | pass |
| stretched, 3 solves (not a registered test) | -0.386 | -0.541 to -0.245 | -0.322 | +0.376 | 30/32 | safe03:3 | -0.264, 27/32 | pass |
| stretched, 6 solves (not a registered test) | -0.211 | -0.304 to -0.117 | -0.180 | +0.478 | 27/32 | safe01w:6 | -0.127, 25/32 | pass |
| S7, 20 orbitals, 3 solves | -0.562 | -0.741 to -0.388 | -0.365 | +1.553 | 59/64 | safe01:3 | -0.343, 56/64 | pass |
| S7, 20 orbitals, 6 solves | -0.184 | -0.355 to -0.014 | -0.189 | +1.580 | 49/64 | safe01w:6 | -0.017, 43/64 | pass |

- S3 passed: each seed alone beats the best rival at 3 and 6 solves.
- S4 passed: at 6 solves the model is below natural orbitals repeated 3 times on 98% of cases (mean -1.48 mHa), with fewer solves (44.8 against 52.1 in all).
- S7 passed, narrowly at 6 solves: the interval ends at -0.014 and against the best rival of each case the mean is -0.017, a tie. The model does carry over to a size it never trained on, but its lead is mostly in the first few solves.
- S6: the added solves take the same time as the rival's, 0.15 s against 0.14 s at 3 solves and 0.29 s against 0.28 s at 6. Six shards shared one GPU, so only the comparison means anything.

## Read this beside the headline
- **The gains are small.** The typical gain is 0.22 mHa at 3 solves and 0.09 at 6. The mean is pulled up by a few stretched molecules (allene, SiO, HNC).
- **The model loses some cases.** Worst: FOOF stretched, +0.38 mHa at 3 solves and +0.48 at 6. ClCN stretched, CS and C2 are also losses or ties.
- **Most of the improvement over PT2 is not the model.** At 80 strings, natural orbitals with heat-bath and ASCI are already 5.06 mHa below PT2 growth in canonical orbitals. Turning the orbitals further with the
  best classical optimiser adds 1.28 mHa in 6 solves. The model adds 1.45, so what learning itself contributes is the last 0.17 mHa.
- **The lead shrinks as solves are added:** 0.37 mHa at 1 solve, 0.31 at 2, 0.30 at 3, 0.17 at 6. L-BFGS allowed up to 60 extra solves (55.8 solves in all on average, against 44.8) ends
  0.03 mHa below the model at 6. The model saves solves; it does not find a better final answer than a long optimisation.
- **The systems are small:** up to 10 electrons in 16 orbitals (20 in S7), 80 strings per spin, cc-pVDZ.
- PS-SCI (arXiv:2612.38221, 23 December 2026) is a newer classical way to choose the strings and was not among the rivals.

## Where the gain comes from (ablation, no bar), mHa below "natural orbitals once"
| extra solves | orbitals turned, strings kept | and strings chosen again |
|---|---|---|
| 1 | -0.673 | -0.805 |
| 2 | -0.922 | -1.100 |
| 3 | -1.011 | -1.270 |
| 6 | -1.081 | -1.455 |

Choosing the strings again without turning the orbitals is the zero line itself, so the strings alone give nothing here.

## What did not go to plan
- The outer script `scripts/v10_locked.sh` was stopped by hand at 06:40, before any energy of a locked molecule had been computed, because it waited for the quantum-start build with the GPU idle. The same commands were then started by hand, the
  primary shards first. No shard crashed and no case was run twice. The record is `results/v10/locked_started`.
- The registration text says 17 molecules of family A and 15 of family B. That is a counting mistake in the text. The locked list in `research/phase9_split.md`, fixed before any training, has 18 and 14, and the split rule says 14 family B formulas.
  The run used the list. All 32 molecules built at both shapes, 64 cases, none dropped.
- Ten development molecules had been scored many times before this run (listed in the registration). The locked gains are smaller than the development ones: -0.30 against -0.39 at 3 solves and -0.17 against -0.23 at 6 (seed 0 on development).

## How to check it
```bash
python scripts/v10_verdict.py --test 'results/v10/locked_test.*.json' --qstart 'results/v10/locked_qstart.*.json' --out /tmp/verdict.json
```
The energies came from `scripts/v10_test.py` with the arguments stored in each file. Inputs were built by `scripts/v9_data.py` (sha256 e74cb845... for 16 orbitals, 61dbc0cc... for 20, b5a6631a... for the quantum start). Weights: checksums in the registration, files on the Hugging Face dataset
`AAJ007/ritzrl-sqd-benchmarks` under `runs/rtx5090-2026-12-24/results/v10/`.

| file | sha256 |
|---|---|
| results/v10/locked_qstart.0.json | 44c497c818fae355eb084f7bc1e55ac6ba955e2f09a62be48ae83d53ec75c087 |
| results/v10/locked_qstart.1.json | 14b18ba98368153eabbe0d1d5614410c5c49f75c7101981a60a3f07a0cdb40dc |
| results/v10/locked_qstart.2.json | 1f2d49bac4af954ca57d04df2c19d5fcf155f7f64d1ee32fb4615c74ae71c9ba |
| results/v10/locked_qstart.3.json | 443b175859ecd558d632fdc85f020b7b28d1932165f53a7df3e1cea3005bfd88 |
| results/v10/locked_qstart.4.json | d69eae879bc3de7725daf113a519b88d1da0580ff94b91cae0bbd3e64f377a3c |
| results/v10/locked_qstart.5.json | e6d7464a9d5d99b1f3f3c0e18d92ae22466bc8230b2d6f72752ad14d688e974c |
| results/v10/locked_test.0.json | af8d9cd63d26ad87280ada337417520b5bad2a1eb9c226c840a799c6655ace88 |
| results/v10/locked_test.1.json | a0ae323d6e6e4929c7e07ba8f87cafa579a2d17bf25c4fc648641cb952663370 |
| results/v10/locked_test.2.json | 22a49b225ea3b2a0e86c151f7cfdc9ffe045f6382b9b41b39fb670076bd99041 |
| results/v10/locked_test.3.json | 916b86b67ccee0d7542a70073d176eb54196580e0b6cee676110a1d97498eb33 |
| results/v10/locked_test.4.json | ee83c8c417cb0d4bc7de33451b39c6cf0116250b7ac1b702834d8c626cf054b4 |
| results/v10/locked_test.5.json | 557ab75005e20f3913ace4b5a045913ba41647762d4dd49cb912edb6b787b68f |
| results/v10/locked_20.0.json | 68e42de86fd0241328b7ff311e0ebeff6b1a47b3f696355639aca087567a11e2 |
