# Preregistration V7 (Phase 7): classical orbitals and pi-orbital gauge

Committed before any Phase 6 locked geometry (1.05, 1.35, 1.65, 2.00, 2.35, 2.90 A) exists.
Phase 6 (PREREGISTRATION_V6.md) runs unchanged except for the deviation below; V7 adds tests on the same locked set.

## Why (development data only: results/v7/dev, bonds 1.10, 1.95, 2.70 A)

- N2 has three degenerate pi pairs. Rotating them changes no physics but changes the closed-shell string subspace.
  Over 8 random orientations the error at 240 strings moved by 0.10-0.46 mHa (max - min) for PT2 growth and
  natural-orbital runs; Phase 5's headline gain was 0.333 mHa.
- Fixing the orientation by minimising sum |(pq|rs)| ("L1 gauge", classical, deterministic) lowered PT2 error at
  240 strings on all three development bonds.
- MP2/CCSD natural orbitals were worse than subspace natural orbitals at 1.95 A; quantum and classical starts in
  MP2/CCSD orbitals gave identical results.

## Hypotheses (unit: bond, draws averaged; 95% bootstrap over the 6 locked bonds, 10,000 resamples, seed 0)

- H7 (classical orbitals): for arm in mp2no:hfsd, ccsdno:hfsd at 240 strings, arm minus sample-start NO+HB+ASCI
  has interval upper bound < +0.10 mHa (non-inferior). Interval entirely above +0.10 mHa means sample-built
  orbitals are better.
- H8 (gain survives gauge): in the L1 gauge, noisy-LUCJ NO+HB+ASCI minus PT2 growth at 240 strings has interval
  upper bound < 0 and NO wins on at least 5 of 6 bonds (unconstrained; singlet-targeted reported alongside).
- H9 (gauge fix helps the baseline): PT2 growth at 240 strings from the classical start has lower error in the L1
  gauge than in PySCF's default orientation: interval of the paired difference below 0.

Lookups and wall seconds are reported. Failures are reported as failures. The locked set is run once.

## Deviation from the Phase 6 frozen code (before any locked data)

robust_fci raised on development bond 2.70 A on a new machine (lowest of 3 Davidson roots spin-mixed). It now
escalates to 6 then 10 roots with the same accept rule. No method code changed. The original RTX 5090 pod no longer
exists; a new RunPod RTX 5090 pod is used.

Second deviation (before any locked data): at 3.20 A CCSD diverged on the new machine and the circuit builder rejected
the amplitudes. ritzrl/sqd.py circuit_amplitudes now pair-symmetrises unconverged amplitudes and falls back to MP2
doubles if they are non-finite or |t2| > 5. Converged cases are unchanged. Any locked bond using the fallback is named.
