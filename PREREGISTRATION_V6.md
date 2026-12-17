# Preregistration V6 (Phase 6)

Part 1 is committed before any Phase 6 geometry, sample or result exists. Part 2 (hypotheses,
methods frozen, pass bars) is committed after development runs and before the locked set is built.

## Part 1. Questions and the locked set

**Questions.** Phase 5 showed that a natural-orbital restart with heat-bath growth and ASCI keep-top
(NO+HB+ASCI) beats PT2 growth at equal string budgets on N2/cc-pVDZ CAS(10e,12o), and that a
classical HF+singles+doubles start matched the quantum start on 4 of 6 bonds. Phase 6 asks:

1. Sampler ceiling. How much does the sampled state matter once the refinement pipeline runs?
   Starts compared at equal shots and equal noise: noisy LUCJ (ours), noiseless LUCJ, the exact
   FCI ground state (noisy and noiseless), time-evolved Hartree-Fock e^{-iHt}|HF>, uniform random
   bitstrings with configuration recovery, and the classical HF+S+D start (no samples).
2. Spin purity. Our closed-shell string space (same strings for alpha and beta) is not closed under
   S^2 (arXiv 2611.18071). How large is <S^2> of our Ritz vectors, and does spin completion of
   the leading determinants lower the error at equal determinant count?
3. Noise model. Does the result hold under asymmetric readout noise (1->0 more likely than 0->1)?
4. External baselines at matched size: qiskit-addon-sqd (its own configuration recovery) and
   PySCF selected CI.
5. Energy differences: non-parallelity error (max minus min error over the bonds of one curve).

**Development set (may be inspected freely).** N2/cc-pVDZ CAS(10e,12o) at 1.10, 1.95 and 2.70 A,
draw seeds 2000-2002, 10,000 shots, budgets 80/160/240 strings.

**Locked confirmatory set (not built until Part 2 is committed).** N2/cc-pVDZ CAS(10e,12o) at
1.05, 1.35, 1.65, 2.00, 2.35 and 2.90 A, draw seeds 3000-3004, 10,000 shots, 5% independent
bit-flip noise for the main comparison, budgets 80/160/240 strings. None of these bonds appears in
any earlier data/ or results/ file (earlier sets: 0.90-3.00 in 0.15 steps, 1.22, 1.52, 1.82, 2.12,
2.48, 3.20). Leakage tests before the run: no file under data/ or results/ names a locked bond, and
the commit that freezes the methods predates the commit that builds the locked set.

**Compute.** Development on the local 4-core machine. The confirmatory run uses the existing
stopped RTX 5090 pod (48 vCPU) once, within the existing RunPod balance, and the pod is stopped
after the run and the backup to the Hugging Face dataset and GitHub.

## Part 2. Hypotheses, frozen methods and pass bars

Written after the development runs (research/phase6_log.md, results/v6/raw/dev*.json) and before the locked set
is built. The code is frozen at the commit that adds this part: scripts/v6_sampler.py, scripts/v6_external.py,
scripts/pod_v6.sh, ritzrl/v4/refinement.py (RITZRL_SPIN_SHIFT).

**Definitions.** Error = E - E_FCI in mHa, with E_FCI from robust_fci (3 Davidson roots, conv_tol 1e-12, lowest
root must have <S^2> < 1e-4). Unconstrained = plain Rayleigh-Ritz in S x S (as Phases 1-5). Singlet-targeted =
every subspace solve in every stage minimises <H> + 0.5 Eh <S^2>, and the reported energy is <H> of that vector;
a singlet-targeted row is valid only if its final <S^2> <= 0.01. Methods: pt2 (PT2 growth from the start's
K0 = 40 strings) and no+hb+asci (Phase 5 pipeline), both charged for every stage. Starts: lucj (noisy LUCJ, 5%
bit flips), lucj_asym (LUCJ, p(0->1) = 0.02, p(1->0) = 0.08), fci0 (noiseless samples of the exact ground state),
uniform (uniform random bitstrings + configuration recovery), hfsd (classical HF + singles + doubles, no samples).
Unit of analysis: one (bond, draw) pair; 6 bonds x 5 draws = 30 pairs. Intervals: 95% bootstrap over pairs,
10,000 resamples, seed 0.

**Primary 1 (does the Phase 5 win survive spin purity).** Singlet-targeted, lucj start, 240 strings:
no+hb+asci has lower mean error than pt2, the paired-difference interval excludes 0, and no+hb+asci wins on at
least 5 of 6 bonds (bond means over draws). Development: 1.95 A 2.22 vs 2.54, 2.70 A 3.22 vs 3.57 mHa.

**Primary 2 (sampler ceiling).** Singlet-targeted, no+hb+asci, 240 strings: the paired mean difference
lucj minus hfsd lies inside +-0.15 mHa with its whole interval inside +-0.15 mHa (equivalence). Pass means the
quantum start adds nothing measurable after refinement at this size; fail in either direction is reported as
the direction found.

**Secondary (reported whatever the outcome; no correction claimed).**
- S1 Spin contamination on fresh bonds: mean unconstrained <S^2> at 240 strings per bond and method. Bar: at
  least one locked bond with mean <S^2> > 0.5 for pt2 (lucj start).
- S2 Cost of spin purity: mean (singlet-targeted minus unconstrained) pt2 error at 240 strings over bonds >= 2.35 A.
  Bar: > 0.5 mHa.
- S3 Same equivalence as Primary 2 for lucj vs uniform and lucj vs fci0, and for pt2; and the same at 80 strings
  (development suggests starts matter more at 80).
- S4 Asymmetric noise: unconstrained no+hb+asci beats pt2 at 240 strings from lucj_asym on at least 5 of 6 bonds.
- S5 External baselines, unconstrained, lucj samples: no+hb+asci has lower error than qiskit-addon-sqd 0.15.0
  (requested max_dim = B; actual string count reported) at B = 160 and 240 on 6 of 6 bonds; and lower error at
  240 strings than PySCF selected CI at its first point with >= 240 strings on at least 5 of 6 bonds.
- S6 Non-parallelity error (max minus min error over the 6 bonds, per draw), every start and method.

**Not claimed.** No result here speaks to real hardware, to larger active spaces, or to wall-clock advantage.
No locked-set result changes these bars; failures are reported as failures. The run happens once.
