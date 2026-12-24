# Pre-registration, Phase 9: one frozen, energy-trained model on molecules it never saw

Written 2026-12-24 while no Hamiltonian or energy of any locked molecule had been computed by any code in this repository.

## Question (from PREREGISTRATION.md, 17 December)
Can one small model, trained with an energy reward, be reused frozen on systems it never saw and give better configurations for
SQD than the alternatives, at the same subspace size?

A configuration is a string of occupied orbitals, so it depends on the orbitals as well as on the string. The model turns the
orbitals; strings are then picked in the turned orbitals by the same heat-bath + ASCI rule for every arm.

## The model
RitzRL stepper (`ritzrl/gpu/stepper.py`, 24,720 parameters). One step reads pair quantities of the current solution, turns the orbitals once
and re-solves once on the same strings. Reward: the Ritz energy after the step. No reference energies are used in training.
Training: `scripts/v10_train.py`, 39 public W4-11 molecules at 6 scales, 12 and 14 orbitals. Three training seeds; all three are evaluated and
none is dropped. Weights are fixed by sha256 below before the locked Hamiltonians are built.

## Locked set
`research/phase9_split.md`, 32 molecules (17 with first-row atoms only, 15 with Al, Si, P, S or Cl, a family absent from training), each at the published
geometry and with every distance scaled by 1.4. cc-pVDZ, up to 10 electrons in 16 orbitals: a size never used in training. Up to 64 cases.
A case is dropped, and named, only if RHF does not converge or the basis has too few orbitals. No other exclusion.

## Pipeline, identical for every arm
1. 80 strings by heat-bath growth + ASCI in canonical orbitals. 2. Natural orbitals, with the angle inside degenerate pairs fixed. 3. 80 strings again.
4. **m extra solves, the only part that differs**: model steps, or a classical orbital optimiser. 5. 80 strings again in the final orbitals; its energy counts.

## Rivals
Tuned on 97 training states only (`scripts/v10_rivals.py`): L-BFGS with curvature floor 0.01 (best on training at m = 3 and 6), and also floors 0.03 and 0.2; Newton with the
exact orbital Hessian plus L-BFGS memory (floor 0.003). Each is capped at exactly m solves. The **best rival** for a given m is the one with the lowest mean energy
on the locked set itself, chosen after the fact, which favours the rivals.
Context arms: PT2, heat-bath, heat-bath + ASCI, natural orbitals repeated 2 and 3 times, and L-BFGS with 60 solves.

## Primary tests, both must pass
Per case, the model value is the mean energy over the three seeds.
- **P1 (m = 3)** and **P2 (m = 6)**: against the best rival at the same m,
  (a) mean difference at least 0.10 mHa in the model's favour, (b) lower on at least 70% of cases, (c) the 95% interval of the mean difference, from 10,000
  bootstrap resamples of molecules (both scales of a molecule kept together, seed 0), excludes zero.

## Secondary tests, each judged alone and all reported
- S1: the primary rule for m = 1 and m = 2.
- S2: the primary rule restricted to family A, and to family B.
- S3: each training seed on its own beats the best rival on average at m = 3 and m = 6.
- S4: at m = 6 the model is below natural orbitals repeated 3 times (more solves) on at least 70% of cases.
- S5: simulated quantum start. Step 1 grows from the 40 most frequent strings of a simulated LUCJ circuit (10,000 shots, 5% bit flips, sampler seed 7000)
  instead of Hartree-Fock. The primary rule for m = 3 and m = 6 on those runs. Simulated samples, not hardware.
- S6: seconds spent in stage 4, model against best rival, reported without a bar.
- S7: size transfer. On the first 6 family A and first 4 family B test molecules (list order) that have enough orbitals, 20 orbitals, published geometry, m = 3 and 6:
  mean difference in the model's favour. Run only if the balance allows, and said so if not.

## What would count as failure
Any miss in P1 or P2 is reported as the model failing its registered test. The locked set is run once.

## How often the development set was looked at
Ten development molecules (20 cases) were scored: headroom and angle-fix tables (1 look), classical arms (3), the first model `run6` (3 scores), the stepper seed 0
(6 scores), rival checks (2 partial). The stepper recipe was not changed after its first score; its development scores were used to decide to register it. So the development gains are
optimistic, and only the locked numbers count.
