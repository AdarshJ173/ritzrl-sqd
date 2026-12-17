# Phase 6 log

All numbers below are from runs in this repository (files named per line). Times UTC, 2026-12-17.

- 15:10 Quantum start confirmed: ritzrl/sqd.py lucj_state is ffsim UCJOpSpinBalanced.from_t_amplitudes(t2, t1, n_reps=2)
  on Hartree-Fock, with CCSD amplitudes from ritzrl/chem.py (used even when CCSD does not converge).
- 15:55 Sampler ceiling, development set (results/v6/raw/dev.json, 81 runs = 9 starts x 3 bonds x 3 draws):
  at 240 strings every start ends within 0.1 mHa of every other (PT2 growth 1.39-1.47 mHa; NO+HB+ASCI 1.09-1.16 mHa,
  mean over bonds 1.10/1.95/2.70 A). Uniform random bitstrings and exact-ground-state samples do as well as noisy LUCJ.
- 16:00 Spin: at 2.70 A every 240-string Ritz vector has <S^2> between 1.9 and 2.9 (singlet = 0). FCI at 2.70 A:
  triplet 0.80 mHa and quintet 2.51 mHa above the singlet ground state.
- 16:10 FCI reference audit (3 roots, conv_tol 1e-12): the Phase 5 reference at 3.20 A (data/v5c/manifest.json) is
  0.137 mHa above the true ground state (-108.779553152 vs stored -108.779416192); 2.12 A exact, 2.48 A within 0.05 uHa.
  Every Phase 5 method's error at 3.20 A is understated by 0.137 mHa (mean over 6 bonds: +0.023 mHa); paired method
  differences are unchanged because all methods share the reference. The dev reference at 2.70 A is 0.017 mHa high.
  Phase 6 builds use robust_fci (scripts/v6_sampler.py).
- 16:20 Singlet-targeted solve (penalty 0.5 Eh x S^2 inside every subspace solve, <H> reported) at 2.70 A, draw 2000:
  PT2 growth 17.35/5.53/1.77 mHa (<S^2> 1.64/2.21/2.09) becomes 23.37/8.02/3.57 mHa (<S^2> 0.002) at 80/160/240;
  HB growth 2.81 -> 7.11 mHa at 240. At stretched bonds the reported accuracy is partly bought with spin contamination.
- 16:25 Dense check at 80 strings: the subspace is not closed under S^2, so the "subspace singlet" depends on the
  penalty (19.02 mHa unconstrained, 20.58 at 0.5 Eh, 21.64 at 2.0 Eh). Phase 6 fixes the penalty at 0.5 Eh.
- 16:30 Spin completion (scripts/v6_spin.py, partner strings of the heaviest determinants) at equal size is worse than
  PT2 growth: 2.70 A, 240 strings, no penalty 2.20 (216+24 partners) and 2.92 (200+40) vs 1.77 mHa; with penalty
  4.18 / 4.36 vs 3.56 mHa. Weight on determinants with an incomplete spin family is only 0.0075, so the contamination
  is a near-degenerate spin mixture, not missing partners. Spin completion is not pursued further.
