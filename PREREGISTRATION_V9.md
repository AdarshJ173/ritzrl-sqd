# Pre-registration, Phase 9: one frozen, energy-trained model on molecules it never saw

Written 2026-12-24 while no Hamiltonian or energy of any locked molecule had been computed by any code in this repository.

## Question (from PREREGISTRATION.md, 17 December)
Can one small model, trained with an energy reward, be reused frozen on systems it never saw and give better configurations for
SQD than the alternatives, at the same subspace size?

A configuration is a string of occupied orbitals, so it depends on the orbitals as well as on the string. The model turns the
orbitals; strings are then picked in the turned orbitals by the same heat-bath + ASCI rule for every arm.

## The model
RitzRL stepper, second version (`ritzrl/gpu/stepper.py`, 25,234 parameters). One step reads pair quantities of the current solution, turns the orbitals
once and re-solves once on the same strings. The tuned L-BFGS turn is one of its inputs, and before training its output is exactly that turn (up to a smooth cap), so
whatever separates it from the rival was learned. Reward: the Ritz energy after each step, whose exact gradient is used. No reference energies enter training.
Training: `scripts/v10_train.py --minutes 7 --procs 14 --M 5 --per 2 --eval_every 90 --hidden 64 --seed S`, S = 0, 1, 2, on 39 public W4-11 molecules at 6 scales with 12 and 14 orbitals.
All three seeds are evaluated and none is dropped. The final weights are used, never a best checkpoint. Their sha256 are in the table below, committed before the locked Hamiltonians are built.
A seed is rerun, with the same number, only if the process crashes.

SHA_TABLE

## Locked set
`research/phase9_split.md`, 32 molecules (17 with first-row atoms only, 15 with Al, Si, P, S or Cl, a family absent from training), each at the published
geometry and with every distance scaled by 1.4. cc-pVDZ, up to 10 electrons in 16 orbitals: a size never used in training. Up to 64 cases.
A case is dropped, and named, only if RHF does not converge or the basis has too few orbitals. No other exclusion.

## Pipeline, identical for every arm
1. 80 strings by heat-bath growth + ASCI in canonical orbitals. 2. Natural orbitals, with the angle inside degenerate pairs fixed. 3. 80 strings again.
4. **m extra solves, the only part that differs**: model steps, or a classical orbital optimiser. 5. 80 strings again in the final orbitals; its energy counts.

## Rivals
Tuned on 97 states drawn from training molecules only (`scripts/v10_rivals.py`): L-BFGS with curvature floor 0.01 (best on training at m = 3 and 6), and also floors 0.03 and 0.2; Newton with the
exact orbital Hessian plus L-BFGS memory (floor 0.01). The untrained stepper is a rival too: it is a classical method (L-BFGS with a refreshed diagonal and no line search) and the control for what learning adds. Each is capped at exactly m solves. The **best rival** for a given m is the one with the lowest mean energy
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

## Code
Energies: `scripts/v10_test.py`. Verdicts: `scripts/v10_verdict.py`, committed before the locked molecules were built. The ablation (turning the orbitals with
strings kept, against turning and re-choosing strings) is printed by the same script without a bar.

## How often the development set was looked at
Ten development molecules (20 cases) were scored many times: headroom, angle-fix, dipole and localisation tables (about 5 looks), classical arms (3), the first model `run6` (4 scores),
the first stepper `s1` (6 scores), a rival check that led to dropping `s1` (1), and the registered recipe `s2` during seed 0 (6 scores), seeds 1 and 2 (6 each). The rival check changed the recipe: the
first stepper led the tuned rival by only 0.1 to 0.4 mHa, so the second one was built on top of that rival. Two runs of the first stepper (seeds 1 and 2) crashed on GPU memory and were abandoned
with that recipe. Development gains are therefore optimistic, and only the locked numbers count.

## Cost
RunPod RTX 5090 at $1.39 per hour. If the balance cannot cover the locked run and its backup, nothing is started.
