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

---

## Amendment 2 (written 2026-12-17, before the selector was trained)

**What happened to test 1.** The GRU generator (MLE warm start) did not beat
plain SQD at noise 0.05 on held-out bond lengths. Test 1 failed. It stays
reported as failed; results in `results/eval_v0_all.json`.

**What we learned first.** A purely classical Epstein-Nesbet selected CI grown
from Hartree-Fock (no quantum samples) reaches 3.5 mHa at 1.15 A and 14.8 mHa
at 2.4 A with 80 strings, 2-3x better than plain SQD. This reproduces the
verdict of arXiv:2608.05314. Any claim must now beat that baseline.

**Test 2.** The RitzRL selector (`ritzrl/selector.py`) is trained with GRPO on
Rayleigh-Ritz energy drops at the TRAIN bond lengths only (1.0, 1.3, 1.6, 1.9,
2.2 A), then frozen. Evaluation: held-out 1.15, 1.45, 1.75, 2.05, 2.4 A, noise
0.02 and 0.05, seeds 0-2, start = plain SQD with 40 strings, then 4 rounds of
10 strings (80 strings total, matched subspace size for every arm).

Arms: plain SQD (more strings from the same samples), random, occupation
heuristic, GRU generator (test 1), AS-SQD-style PT2 acquisition from the same
SQD start, classical EN selected CI from HF (no sampler), RitzRL selector.

**Success criterion.** At noise 0.05, the frozen selector has a lower mean
error than BOTH the PT2 acquisition arm and classical selected CI on at least
4 of the 5 held-out bond lengths. We also report the paired seed-by-seed
difference against PT2 (15 pairs) with a sign test. A smaller win that does not
meet this bar is reported as not meeting it.
