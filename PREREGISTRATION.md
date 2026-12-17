# Pre-registered test (written before any generator training)

Date: 2026-12-17, before the generator existed.

## Question
Can one small generator, trained with an energy-drop reward on some N2 bond
lengths, be reused **frozen** on bond lengths it never saw and pick better
configurations for SQD than the alternatives, at the same subspace size?

## Setup
- Molecule: N2, cc-pVDZ, active space 10 electrons in 12 orbitals (627,264 determinants). Exact FCI is the ground truth.
- Train bond lengths (Å): 1.0, 1.3, 1.6, 1.9, 2.2
- Held-out bond lengths (Å): 1.15, 1.45, 1.75, 2.05, 2.4 (never seen in training)
- Sampler: simulated LUCJ circuit from CCSD amplitudes, 20,000 shots, bit-flip noise p in {0.02, 0.05}.
- Start: plain SQD keeping the K0 = 40 most frequent recovered strings (1,600 determinants).
- Each method then adds 40 strings in 4 rounds of 10, re-diagonalizing after each round (final 80 strings, 6,400 determinants).

## Methods compared at equal final size (80 strings)
1. **More shots**: plain SQD keeping the 80 most frequent strings.
2. **Random**: 40 random valid strings.
3. **Occupation heuristic** (classical): most likely strings under independent orbital occupations from the current solution.
4. **RitzRL generator, frozen**.

## Success criterion (decided now)
At noise 0.05, the frozen generator has lower FCI error than **every** other
method on at least 4 of the 5 held-out bond lengths, averaged over 3 seeds.
Anything less is reported as a failure, with the numbers.

## Prior work we do not claim
- GRPO/RL on SQD subspace energy per molecule: IBM, arXiv 2612.18880 (SERL).
- Transferable generative SQD trained by likelihood, electron-count masking: arXiv 2611.16080 (TGen-SQD).
Our only claim is the frozen transfer of an energy-reward-trained generator, tested above.
