# Preregistration V8 (Phase 8): the undeclared orbital orientation in SQD benchmarks

## Part 1. Questions and the locked set (committed before any Phase 8 result exists)

**Why.** Canonical orbitals of a molecule with degenerate pairs are not unique. Turning a pair by any angle leaves
the orbital energies, the Hartree-Fock energy and the FCI energy unchanged, but it changes which strings are
important, and so the energy of any fixed-size string subspace. Our own Phases 1 to 5 took whatever orientation the
SCF returned (symmetry off) and never reported it. Phase 7 saw 0.10 to 0.46 mHa of spread on three N2 bonds, with
one classical start and two methods.

**Questions.**
1. Size. How large is the spread over random orientations compared with the spread over independent shot draws?
2. Rankings. If method A is run in one orientation and method B in another, as happens when two papers are compared,
   how often does the ranking differ from the same-orientation ranking?
3. Generality. Does it appear in linear molecules other than N2, and vanish in molecules without degenerate pairs?
4. Remedy. Does the deterministic, classical L1 orientation remove the ambiguity, and does it cost accuracy?

**Development set (may be inspected freely).** N2/cc-pVDZ CAS(10e,12o) at 1.10, 1.95, 2.70 A and CO/cc-pVDZ
CAS(10e,12o) at 1.128 and 1.692 A.

**Locked set (not built until Part 2 is committed).**
- N2/cc-pVDZ CAS(10e,12o) at 1.18, 1.48, 1.78, 2.08, 2.42, 2.75 A.
- CO/cc-pVDZ CAS(10e,12o) at 1.20, 1.55, 1.95 A.
- C2H2/6-31G CAS(10e,12o), C-H 1.063 A, C-C at 1.203, 1.50, 1.80 A.
- Negative controls with no degenerate pair: H2O/6-31G CAS(8e,10o) at 1.05 and 1.65 A.
Orientation seeds 4000 to 4015, draw seeds 5000 to 5004. No locked geometry is in any earlier data/ or results/
file. The Phase 6 and 7 locked set is separate and stays under its own preregistrations.

**Part 2** (hypotheses, frozen methods, pass bars) follows the development runs and precedes the locked build.
The locked set is run once. Failures are reported as failures.
