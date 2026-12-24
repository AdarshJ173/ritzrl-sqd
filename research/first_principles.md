# From the Hamiltonian to the features: what should transfer, and why

Written before the first real training run of Phase 9. Predictions at the end are to be checked, not assumed.

## 1. The problem
With nuclei fixed, the electrons in a chosen set of n orbitals have the Hamiltonian

  H = sum_pq h_pq E_pq + 1/2 sum_pqrs (pq|rs) (E_pq E_rs - delta_qr E_ps),    E_pq = a+_p,up a_q,up + a+_p,dn a_q,dn.

A configuration is a string of occupied orbitals for the up electrons times one for the down electrons.
SQD takes K strings and diagonalises H in the K x K products. The lowest eigenvalue E(S) obeys E(S) >= E_exact
(variational principle), and adding strings can only lower it (Cauchy interlacing). So two choices at the same K can be
compared by energy alone: lower is better, and no exact reference is needed to train on it.

## 2. Why one configuration helps
Let |Psi> be the current solution with energy E, and let D be an outside determinant. Diagonalising in {|Psi>, D} gives

  dE = (Delta - sqrt(Delta^2 + 4 |V|^2)) / 2,   V = <D|H|Psi>,   Delta = <D|H|D> - E.

For |V| << Delta this is the Epstein-Nesbet term -|V|^2/Delta. That is what PT2 selection scores. V is a sum over the
configurations already present, so signs matter: heat-bath keeps only the largest single term and loses the interference.

## 3. What the choice of orbitals does
Turn the orbitals by U = exp(kappa), kappa antisymmetric. H is the same operator, so the exact energy inside the active
space does not change. E(S) does change, because "K strings" now names a different subspace. So for a fixed K

  E_best(K) = min over U, S of E(U, S)  <=  min over S of E(1, S).

The right side is the limit of every string selector in the usual orbitals, however good it is. This is why Tests 1 to 3
had no room at 12 orbitals, and why a selector that also picks U can pass that limit.

The slope is exact and cheap (Hellmann-Feynman, with the eigenvector fixed):

  dE/dkappa_pq = 2 (F_pq - F_qp),   F_pq = sum_r h_pr g_rq + sum_rst (pr|st) G_qrst,

from the one- and two-electron density matrices of the current K x K solution. This is the training signal. The code obtains
it by automatic differentiation of the energy expression and checks it against finite differences (scripts/gpu_check.py).

## 4. What must not matter
- **Sign of an orbital.** phi_p -> -phi_p flips every quantity with an odd number of p's. kappa_pq must flip when either
  sign flips. So the output is sum_k (sign-free number)_k x (pair quantity that flips)_k. Nothing else is allowed.
- **Order of orbitals.** The same function is applied to every pair, so a relabelling relabels the output.
- **Number of orbitals.** Nothing in a pair function refers to n, so the model can be used at sizes it was not trained on.
- **Energy zero.** Only Fock-energy differences set the size of a turn: gradient / curvature, with curvature of a
  pair about 2 (n_p - n_q)(f_q - f_p). Features are divided by such a gap.
- **Growth of the molecule.** Integrals between nearby orbitals keep their size as a molecule grows, and exchange-type
  ones fall with distance. Local pair quantities are therefore expected to transfer. Total energies are not, and are not inputs.

## 5. A symmetry trap, derived and then seen
If the molecule has a mirror or inversion centre and orbitals p and q have opposite parity, then every pair quantity built from
H and a symmetric state is exactly zero: F_pq = 0, gradient = 0, (pq|pp) = 0. A sign-respecting model built only from those
outputs kappa_pq = 0 for ever. But the best K-string frame may break the symmetry (localised orbitals), in two mirror-image
ways of equal energy. The energy is then even in kappa_pq, flat to first order at zero.
The lowest-order operator that connects opposite parities is the position operator, so the dipole matrix <p|r|q> is the
natural extra input. Flipping its axis gives the mirror image, with the same energy, so no information about the
choice of axis direction leaks into the result.

Seen on development data (results/v9/overfit_nodipole.json, 14 orbitals, 80 strings), fitting one molecule at a time without
the dipole input: CO, no inversion centre, model 1.21 of the 1.34 mHa that free adjustment of kappa finds; N2, inversion centre,
model 1.59 of 2.67.

## 6. Predictions, to be tested
P1. With the dipole input, the model closes most of the remaining N2 gap when fitted to N2 alone.
P2. The gain is larger for stretched bonds and small K, and vanishes as K covers the space.
P3. A model trained at 12 and 14 orbitals keeps its gain at 16 without retraining.
P4. Molecules with third-row atoms, never seen in training, gain less than first-row ones, because their valence
    integrals are smaller and sit outside the training range.

## Sources read
Holmes, Tubman, Umrigar, heat-bath CI (arXiv:1606.07453 not yet opened in full, cited here for the method name only).
Tubman et al., ASCI (arXiv:1603.02686). Reinholdt et al., limits of QSCI (arXiv:2501.07231). PrOSCI (arXiv:2612.29406).
Sections 1 to 5 are derived here from the definitions rather than quoted.

## What happened to the predictions
- P1 failed. Dipoles moved the N2 fit from 1.59 to 1.33 of 2.67 mHa, so they did not close the gap. The real cause was that natural orbitals leave the angle
  inside a degenerate pair (the two pi orbitals of a linear molecule) undefined; fixing it by an L1 rule, for every arm, removed the problem.
- P2 holds on development data for stretched bonds (gains about twice as large). P3 and P4 are decided by the locked test in `PREREGISTRATION_V9.md`.
