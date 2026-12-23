# Phase 7 log (2026-12-23, RunPod RTX 5090, 24 vCPU quota; CPU-bound work)

Development and exploratory numbers. Errors in mHa against active-space FCI. Not confirmatory.

- Reference solver: 3-root robust_fci raised at 2.70 A on this machine (spin-mixed lowest vector); escalation added.
- CCSD diverged at 3.20 A on this machine and broke the LUCJ circuit; fallback added (circuit_amplitudes). The
  exploratory gauge rerun therefore covers 5 of the 6 Phase 5 bonds.
- Classical orbitals (results/v7/dev/classical*.json), 240 strings, 1.95 A: MP2 2.276, CCSD 2.331 vs Phase 6
  subspace natural orbitals 1.83-1.99. Quantum (LUCJ) and classical starts give identical values in MP2/CCSD bases.
- Iterated classical natural orbitals (iter*.json): helps at some stretched bonds, not consistently. Not promoted.
- Pi gauge (gauge.json, 8 random orientations): max - min at 240 strings 0.10-0.46 mHa.
- Phase 5 bonds rerun (results/v7/gauge5), mean over 5 bonds x 5 draws, noisy LUCJ start:

| gauge | PT2 80/160/240 | NO+HB+ASCI 80/160/240 | gain at 240 |
|---|---|---|---|
| PySCF default | 12.318 / 4.123 / 1.807 | 8.942 / 3.174 / 1.418 | 0.389 |
| L1 fixed | 10.962 / 3.582 / 1.634 | 8.680 / 3.036 / 1.314 | 0.320 |

The natural-orbital gain survives the gauge fix but is smaller, and part of the old gap was a weak PT2 baseline.
