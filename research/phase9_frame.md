# Phase 9: can one small frozen model win on unseen molecules?

Status: development. Early numbers, not final.

## The locked test list (the only one that counts)
Full list with checksums: `research/phase9_split.md`. It is `data/w411/molecules.json`, entries with `"part": "test"`, produced by the rule at the top of `scripts/v9_data.py` before
any training on these molecules: alf allene b2h6 becl2 bf3 bhf2 c2 ccl2 cl2o clcn clf cs dioxirane f2co foof formic glyoxal
hcn hnc hnnn hocl hof methanol n2h4 nccn nh2cl propyne s2o s3 sio so2 so3 (32 molecules, 14 formulas with third-row atoms).
This replaces an earlier hand-picked list (H2O, HCN, C2H2, H2CO, BF) that was only ever a comment in `ritzrl/gpu/mols.py`.
Why it changed: the geometries now come from a public set, and the split follows a rule instead of our choice. H2O moved to
training because earlier phases had already used it. No energy of any molecule on either list had been computed in Phase 9
when the list changed. H2CO is now development; C2H2 and BF are training.

What is real here: the geometries are published ones (W4-11, CC-BY-4.0). Hamiltonians are computed by us from them in a
truncated active space. Every selection start is classical; no quantum samples or hardware data are used in Phase 9 so far.

## The question, unchanged from PREREGISTRATION.md
One small model, trained with an energy reward, reused frozen on systems it never saw, picking better configurations at
the same subspace size than the alternatives.

## Why Tests 1-3 could not win
- At 12 orbitals and 80 strings, an exact-FCI ranking of strings was within 0.3 mHa of PT2. No model can win there.
- The heat-bath gap is ranking. But PT2 restricted to the heat-bath pool already closes it (1.83 vs 1.80 mHa at 240
  strings, research/phase4_diagnostics.md) and its cost is pool x K, not all strings x K. A learned cheap ranker would
  only tie with that classical rule, so it is dropped as the headline.
- What a configuration is depends on the orbitals it is written in. Phase 5 showed the orbital change is where the gain is.

## Design
The model turns the orbitals, and strings are then picked in the turned frame. A configuration is a string of occupied
orbitals, so choosing the frame changes which configurations are available. Energy is the only training signal. A second,
separate string-ranking head is planned, with an ablation (frame only, strings only, both).

## Prior work read before training (2026-12-24)
- 2605.04174 predicts optimised orbitals with a graph network, trained on H4/H6 and transferred to H8-H12 in STO-3G for
  a pair-ansatz VQE, by regression on optimised orbitals. Errors are of order 10 mHa and more; no selected CI or SQD.
- 2612.29406 and 2612.12997 optimise orbitals for selected CI / SQD separately for each molecule. No learned model.
- 2611.16080 (TGen-SQD) transfers a frozen string generator across H10 bond lengths, trained by likelihood.
- 2605.10348, 2606.24332, 2607.20585 train a determinant selector again for each system (or each iteration).
- 2612.38221 (PS-SCI, 23 December 2026) selects the half-strings of an SQD product space classically, by perturbative pair weights with an accept-only-if-lower
  rule, and beats published SQD on N2, coronene and iron-sulfur clusters. Same subspace shape as here, much larger systems, fixed orbitals, nothing learned.
  It is the strongest published string-selection reference and has not been run in this project. It works on the strings and this model on the orbitals, so the two could be combined.
- 2611.05941 samples a quantum state in several rotated orbital frames, natural orbitals of the state or of its residual. Frames are built per state; no model is trained across molecules.
- CASNet (Van Workum et al., ChemRxiv 2023, lwj87; known here only from the reference list of 2605.04174, not read) learns complete-active-space orbitals with a message-passing network. To be read before any novelty claim.
- Not found so far: one frozen model, trained on energy across molecules, that supplies the orbital frame for selected CI
  or SQD on unseen molecules. That is a search result, not proof that none exists.

## Baselines any claim must face, cost charged
heat-bath, PT2, ASCI, natural orbitals + heat-bath + ASCI (the Phase 5 method), iterated natural orbitals at the same
number of solves, a tuned gradient step on the orbitals at the same number of solves, and full per-molecule orbital
optimisation (known classical work; the expensive target, not something the model is expected to beat).

## Log
Raw files: public dataset AAJ007/ritzrl-sqd-benchmarks, `runs/rtx5090-2026-12-24/results/v9/`.

### 05:27-05:34 UTC, headroom (scripts/v9_headroom.py at 1df7fcb; headroom16.json sha256 56b0c321...)
CAS(10e or 8e, 16o), cc-pVDZ, hand-picked development molecules. Energy relative to PT2 growth in canonical orbitals, mHa.
"NO+HB+ASCI" is the Phase 5 method; "iterated NO" its best of three more rounds; "optimised" is full per-molecule orbital
optimisation alternated with selection (known classical work, hundreds of solves).

| molecule | strings | HB | HB+ASCI | NO+HB+ASCI | iterated NO (best) | optimised | room over NO+HB+ASCI |
|---|---|---|---|---|---|---|---|
| N2 1.10 | 80 | 7.06 | -0.63 | -8.65 | -9.31 | -10.29 | 1.64 |
| N2 1.80 | 80 | 8.76 | -1.98 | -11.43 | -12.17 | -13.90 | 2.47 |
| N2 2.40 | 80 | 12.97 | -2.75 | -14.29 | -17.88 | -26.71 | 12.42 |
| CO 1.128 | 80 | 4.47 | 0.00 | -8.06 | -8.26 | -10.26 | 2.20 |
| CO 1.90 | 80 | 5.08 | -0.42 | -10.87 | -11.06 | -13.65 | 2.78 |
| HF 0.917 | 80 | 6.21 | 0.21 | -7.81 | -7.85 | -8.69 | 0.88 |
| HF 1.80 | 80 | 3.85 | -0.02 | -10.35 | -11.01 | -11.41 | 1.06 |
| NH3 1.00 | 80 | 2.89 | 0.05 | -2.48 | -2.46 | -4.36 | 1.88 |
| N2 1.10 | 240 | 0.81 | 0.11 | -1.97 | -2.42 | -2.52 | 0.55 |
| N2 1.80 | 240 | 3.17 | -1.15 | -6.40 | -6.76 | -7.49 | 1.09 |
| N2 2.40 | 240 | 3.72 | -0.56 | -7.12 | -7.45 | -8.32 | 1.20 |
| CO 1.128 | 240 | 0.90 | 0.05 | -2.09 | -1.93 | -2.45 | 0.36 |
| CO 1.90 | 240 | 1.36 | 0.06 | -3.12 | -3.16 | -3.75 | 0.63 |
| HF 0.917 | 240 | 0.41 | 0.03 | -1.22 | -1.22 | -1.22 | 0.00 |
| HF 1.80 | 240 | 0.42 | 0.02 | -1.34 | -1.37 | -1.34 | 0.00 |
| NH3 1.00 | 240 | 0.31 | 0.00 | -0.74 | -0.74 | -0.75 | 0.01 |

Reading: the room is in the frame and at small budgets. Iterating natural orbitals is not monotone and leaves most of it.
At 240 strings and hydrides there is nothing left to win, so 80 strings is the budget to test at.

### 05:33 UTC, first training try (scripts/v9_train.py, hand-picked molecules, results/v9/run1)
Stopped at step 30 of a planned 5 minutes: gains over natural orbitals 0.02 to 0.11 mHa, 3 s per step. Too slow to judge.
Cause found later: a tiny eigenproblem was being solved on the GPU, which costs milliseconds each time.

## Development results (10 molecules never trained on, two shapes each; early numbers, not claims)
CAS(up to 10e, 16o), 80 strings, mean energy in mHa relative to "natural orbitals once" (NO with the pair angle fixed + heat-bath + ASCI).
Lower is better. Every optimiser arm gets the same number of extra solves m. Raw files: `results/v10/`.

### 06:08 UTC, first stepper `s1` against tuned rivals (first 10 of 20 cases; commit 749241f)
| arm | published m=3 | published m=6 | stretched m=3 | stretched m=6 |
|---|---|---|---|---|
| L-BFGS, floor 0.2 (untuned) | -0.62 | -0.94 | -1.26 | -1.69 |
| L-BFGS, floor 0.03 | -0.87 | -1.26 | -1.55 | -2.02 |
| L-BFGS, floor 0.01 (tuned) | -0.95 | -1.14 | -1.69 | -2.26 |
| Newton + BFGS | -0.77 | -1.14 | -1.03 | -1.74 |
| RitzRL s1 | -1.11 | -1.40 | -2.11 | -2.55 |

Against the untuned rival, s1 led by 0.5 to 0.85 mHa. Tuning the rival on training molecules took about half of that lead away.

### 06:10 UTC, second stepper `s2`: the tuned L-BFGS turn is its input and its starting point
Before training it matches the tuned rival; everything after that is learned.
| seconds of training | published m=3 | published m=6 | stretched m=3 | stretched m=6 | wins at m=3 |
|---|---|---|---|---|---|
| tuned L-BFGS | -0.82 | -1.09 | -1.51 | -2.25 | |
| 0 | -0.86 | -1.24 | -1.53 | -1.92 | 9/20 |
| 90 | -1.09 | -1.32 | -2.10 | -2.37 | 19/20 |
| 180 | -1.18 | -1.40 | -2.23 | -2.68 | 20/20 |

### Rival tuning, training molecules only (97 states, `results/v10/tune_*.json`)
| rival | m=3 | m=6 |
|---|---|---|
| L-BFGS floor 0.01 | -0.425 | -0.594 |
| L-BFGS floor 0.03 | -0.415 | -0.580 |
| L-BFGS floor 0.003 | -0.382 | -0.544 |
| Newton + BFGS floor 0.01 | -0.380 | -0.504 |
| L-BFGS floor 0.06 | -0.356 | -0.565 |
| L-BFGS floor 0.2 | -0.338 | -0.475 |
| Newton floor 0.003 | -0.254 | -0.343 |

### Tried and dropped
- Localised (Boys) natural orbitals: 2 to 8 mHa worse.
- Dipole inputs to close the N2 gap: failed (prediction P1 in `first_principles.md`). The cause was a free angle inside degenerate pairs.
- One-shot frame model `run6`: stopped improving at -0.41 (published) and -0.78 (stretched).

### 06:21 UTC, safeguarded rivals and per-case wins (`results/v10/dev_s2.*.json`, `safe_*.json`)
A line search throws solves away on some stretched molecules (ozone, N2O and CO2 at 1.4 gained nothing at m = 1), so the L-BFGS rival above was not the strongest fair one.
A trust-radius version that never wastes a solve was added and tuned on 68 training states from 20 molecules.
| arm | published m=3 | published m=6 | stretched m=3 | stretched m=6 |
|---|---|---|---|---|
| L-BFGS floor 0.01 | -0.822 | -1.088 | -1.512 | -2.253 |
| L-BFGS floor 0.03 | -0.872 | -1.274 | -1.868 | -2.294 |
| L-BFGS floor 0.2 | -0.648 | -0.943 | -1.510 | -2.062 |
| safeguarded, floor 0.01, radius 0.1 | -0.907 | -1.281 | -1.744 | -2.380 |
| safeguarded, floor 0.01, radius 0.3 | -0.980 | -1.284 | -1.837 | -2.447 |
| safeguarded, floor 0.03, radius 0.3 | -0.873 | -1.273 | -1.741 | -2.172 |
| **RitzRL s2, seed 0** | **-1.235** | **-1.447** | **-2.362** | **-2.739** |

Lower than every rival on 20 of 20 cases at m = 3 and m = 6, also against the best rival of each case. On the smaller training systems the lead nearly closes at m = 6
(-0.491 against -0.457): both are close to the bottom there. So the gain is in reaching the good frame in fewer solves, and it shrinks as solves are added.
