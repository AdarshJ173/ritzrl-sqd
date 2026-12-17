# Pre-registration, Phase 4

Committed before any confirmatory data below is run through a Phase 4 method. Earlier phases are
in PREREGISTRATION.md. Any later change is an amendment with its own commit and date.

## Part 1. Real IBM-hardware samples (Amendment R1, 2026-12-17)

**Source.** github.com/AlainChance/SQD_Alain, MIT licence, Zenodo concept DOI
10.5281/zenodo.25308584 (as given in the repo's CITATION.cff). Each run directory holds the bitstrings
measured on IBM hardware (ibm_fez or ibm_torino) for an LUCJ circuit, plus the molecule, basis,
symmetry and frozen core used. We rebuild the Hamiltonian the same way as the upstream code
(scripts/v4_realdata_build.py) and accept a system only if our SCF energy matches the upstream
notebook within 1e-6 Ha and our FCI matches the upstream FCI. Samples are read with a restricted
unpickler (ritzrl/realdata.py); no upstream code runs.

**What is real here.** The bitstrings, including all device noise. Nothing is re-simulated. The
reference is exact FCI in the same active space.

**Split.** Fixed now, before any method below runs on these samples.

| role | system (run) | orbitals | strings | shots |
|---|---|---|---|---|
| development | H2O 6-31G (ibm_fez, manual job) | 13 | 1,287 | 50,000 |
| development | CH2 singlet 6-31G (ibm_fez, manual job) | 13 | 715 | 50,000 |
| held-out | N2 6-31G, 1.0 Å (ibm_fez, manual job) | 16 | 4,368 | 200,000 |
| held-out | N2 6-31G, 1.0 Å (ibm_fez, second job) | 16 | 4,368 | 10,000 |
| held-out | C2H4 STO-6G (ibm_fez, manual job) | 14 | 3,003 | 50,000 |
| held-out | C2H4 STO-6G (ibm_fez, second job) | 14 | 3,003 | 50,000 |
| held-out | CO2 STO-6G (ibm_fez) | 15 | 1,365 | 75,000 |
| excluded | LiH 6-31G (2 electrons per spin: 55 strings, too small to test selection) | 11 | 55 | 1,000 |
| excluded | CH4 6-31G (FCI of 38M determinants not run on our CPU budget) | 17 | 6,188 | 100,000 |
| excluded | all cc-pVDZ runs (no FCI reference) and open-shell CH2 triplet | | | |

The two 1,000-shot development duplicates (H2O and CH2 second jobs) may also be used for
development. Held-out runs are not inspected (no sample statistics, no method runs) until the
method and settings below are frozen in a commit that says so.

**Protocol.** For every system: 5 seeds, each seed = a fixed random half of the shots, as in v3.
Start = plain SQD with configuration recovery, 40 strings. Budgets K = 80, 160, 240 strings
(capped below the full string count). Methods: plain SQD at K (most frequent recovered strings),
heat-bath growth (top-8 parents), PT2 growth, and from each grown set the fixed-size rules
keep_top (ASCI-style), swap_pt2, swap_hb and swap_cen2hb, as implemented in
ritzrl/v4/refinement.py at the freezing commit. The frozen rl3 selector is run only if its
published weights can be loaded unchanged; it gets no retraining on these systems.

**Criteria (per held-out run, per K).**
- R1: a refinement rule "beats PT2 growth" if its error is lower by at least 0.1 mHa on at least
  4 of 5 seeds; the sign count and the mean paired difference are both reported.
- R2: the same against ASCI keep_top, which is the baseline any new rule must beat.
- R3: cost. Every rule reports solves, sum of K^2 over solves, screening lookups, solve seconds
  and scoring seconds. A rule that wins only at higher total cost is reported as such.
- Variational guard: any energy below E_FCI - 1e-9 Ha halts the run.

No result on held-out runs changes these criteria. Failures are reported as failures.

## Part 2. Fresh N2 geometries and Targets A-G

To be written and committed before any fresh geometry is generated (Step 3). Development bonds
are 1.15, 1.45, 1.75, 2.05 and 2.40 Å.

**Freeze (Part 1).** The methods and settings for Part 1 are frozen by the commit that adds this
paragraph: ritzrl/v4/refinement.py and scripts/v4_swapgrid.py as of that commit, m = 10, at most
8 swap iterations, heat-bath top-8 parents, budgets 80/160/240, seeds 0-4. Held-out runs are
executed once, by scripts/pod_v4.sh.
