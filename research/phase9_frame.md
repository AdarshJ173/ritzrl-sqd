# Phase 9: can one small frozen model win on unseen molecules?

Status: development. Early numbers, not final. The locked test molecules (H2O, HCN, C2H2, H2CO, BF) are left out of the builder.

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
- Not found so far: one frozen model, trained on energy across molecules, that supplies the orbital frame for selected CI
  or SQD on unseen molecules. That is a search result, not proof that none exists.

## Baselines any claim must face, cost charged
heat-bath, PT2, ASCI, natural orbitals + heat-bath + ASCI (the Phase 5 method), iterated natural orbitals at the same
number of solves, a tuned gradient step on the orbitals at the same number of solves, and full per-molecule orbital
optimisation (known classical work; the expensive target, not something the model is expected to beat).
