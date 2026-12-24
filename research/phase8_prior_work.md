# Phase 8 prior work check (2026-12-24)

Searched alphaXiv for controls on quantum samples in SQD/QSCI and for the effect of degenerate-orbital orientation.
Each ID below was opened, and the statement next to it comes from the paper's own pages.

## Already known, so not ours to claim

- **Random bitstrings plus configuration recovery match real hardware.** Vaquero-Sabater et al., arXiv 2605.23697
  (May 2026): on N2/cc-pVDZ (10e,26o), uniform random bitstrings with the Hartree-Fock determinant and recovery
  "nearly overlap" the published hardware energies at equal determinant number. A random-sample null test on N2
  would repeat this.
- **Refinement erases the start.** Brabec and Veis, arXiv 2612.20207 (Dec 2026): in Cu2 one refinement step takes a
  16.5 mHa gain to 0.3 mHa, and a single-determinant start gets within 0.5 mHa of every sampled start. They also
  show that the gain from a circuit depends strongly on the orbital basis (0.8 to 28.8 mHa for one [2Fe-2S] state).
- **Classical selection at equal product-space size beats samples.** Khandelwal et al. (PS-SCI), arXiv 2612.38221
  (23 Dec 2026): 3.7 to 8.6 mHa below SqDRIFT on ibm_boston for N2 at 3.0 A. They report the spin contamination of
  product spaces (<S^2> 2.20 to 2.48 for stretched N2) and fix it with spin closure.
- **Classical graph search matches Krylov samples** on Heisenberg models: Rosanowski et al., arXiv 2612.37793.
- **Orbital rotations that lower the Hamiltonian 1-norm** are established for quantum resource cost: Koridon et al.,
  arXiv 2103.14753. Our "L1 gauge" borrows that objective.

So our Phase 6 results on starts and on spin are confirmations at a small size, not discoveries.

## Not found

No paper found that measures how much SQD or selected-CI errors move under the arbitrary rotation inside a
degenerate orbital pair, or that reports the orientation as a setting. This is a search result, not proof that
none exists. Brabec and Veis is the closest: they rotate orbitals on purpose, between physically different bases.
The point tested here is narrower. Canonical orbitals of a linear molecule are not unique: each degenerate pi pair
can be turned by any angle at no change in orbital energies, Hartree-Fock energy or FCI energy. Two people who run
the same molecule, basis and method can therefore get different subspace energies. N2 is the field's most used test.
