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
