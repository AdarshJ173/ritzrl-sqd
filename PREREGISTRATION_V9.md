# Pre-registration, Phase 9: one frozen, energy-trained model on molecules it never saw

Written 2026-12-24, sealed by the commit that adds the weight checksums, while no Hamiltonian or energy of any locked molecule had been computed by any code in this repository.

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
A seed is rerun, with the same number, only if the process crashes; none did. Seed 0 was trained at commit f1f28b4, seeds 1 and 2 at 3b3ef31 or later;
the commits between changed only comparison code and memory use, not the training step.

| seed | file | sha256 |
|---|---|---|
| 0 | results/v10/s2/model.pt | 2519a2e18905bc8a4a4bbb036a953f77948b849c6864b2075240b0fa79a5b6f4 |
| 1 | results/v10/s2_seed1/model.pt | e032d7ca773f7bf6b00aee587ebd78ac5e2b31e58610ba7fd10bb73b6e3e829a |
| 2 | results/v10/s2_seed2/model.pt | 95d1da8da8c4b7f525e9f205021302be40b5e863d0190a1894a26d5fe9a4e4f2 |

Development means of the three seeds, mHa: m = 3 published -1.235, -1.219, -1.214, stretched -2.362, -2.302, -2.320; m = 6 published -1.447, -1.434, -1.441, stretched -2.739, -2.732, -2.694.

## Locked set
`research/phase9_split.md`, 32 molecules (17 with first-row atoms only, 15 with Al, Si, P, S or Cl, a family absent from training), each at the published
geometry and with every distance scaled by 1.4. cc-pVDZ, up to 10 electrons in 16 orbitals: a size never used in training. Up to 64 cases.
A case is dropped, and named, only if RHF does not converge or the basis has too few orbitals. No other exclusion.

## Pipeline, identical for every arm
1. 80 strings by heat-bath growth + ASCI in canonical orbitals. 2. Natural orbitals, with the angle inside degenerate pairs fixed. 3. 80 strings again.
4. **m extra solves, the only part that differs**: model steps, or a classical orbital optimiser. 5. 80 strings again in the final orbitals; its energy counts.

## Rivals
All tuned on training molecules only. Each uses at most m solves (the safeguarded ones exactly m). The model must beat the one that turns out best.
- `lbfgs01`, `lbfgs03`, `lbfgs2`: L-BFGS with a line search, curvature floors 0.01, 0.03, 0.2; `lbfgs01s`: floor 0.01 with the largest turn capped at 0.1.
- `safe01`, `safe01w`, `safe03`: the safeguarded optimiser. The same L-BFGS turn inside a trust radius (0.1, 0.3, 0.3; floors 0.01, 0.01, 0.03), no line search, so **no solve is lost to a
  rejected step**; on an uphill step it returns to the best frame and halves the radius (`safe03` returns only when 2 mHa uphill). This is the model's own starting rule without training: the main control.
- Newton with the exact orbital Hessian was weaker on training molecules at m = 3 and 6 and 2 to 3 times slower, so it is not in the locked run.
The **best rival** for a given m is the one with the lowest mean energy on the locked set itself, chosen after the fact, which favours the rivals.
Reported beside it, without a bar: wins against each rival, and against the best rival of each single case (an oracle over seven optimisers).
Context arms: PT2, heat-bath, heat-bath + ASCI, natural orbitals repeated 2 and 3 times, and L-BFGS with 60 solves.
The model's own uphill rule (return to the best frame when 2 mHa uphill) is unchanged: two alternatives gave identical results on 68 training states.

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
- S6: seconds spent in stage 4, reported without a bar. The locked run is split into shards that share one GPU, so its seconds are only comparable between arms, not absolute; clean seconds come from an unsharded development run.
- S7: size transfer. The same 32 molecules and both shapes in 20 orbitals (15,504 strings per spin, training stopped at 14 orbitals), m = 3 and 6, same rivals, same rule as the primary tests.
  Molecules whose basis is too small for 20 orbitals are named and left out. Run after the primary set, only if the balance allows, and said so if not.

## What would count as failure
A case missing from any arm is not silently dropped: it is named. Any miss in P1 or P2 is reported as the model failing its registered test. The locked set is run once.

## Code
The primary run is `scripts/v10_locked.sh` and the size check is `scripts/v10_locked20.sh`, after a backup; it refuses to start without the checksums, with uncommitted code, or a second time. If a shard crashes for a technical reason, only its
missing cases are run again with the same code, and that is written down.
Energies: `scripts/v10_test.py`. Verdicts: `scripts/v10_verdict.py`, committed before the locked molecules were built. The ablation (turning the orbitals with
strings kept, against turning and re-choosing strings) is printed by the same script without a bar.

## How often the development set was looked at
Ten development molecules (20 cases) were scored many times: headroom, angle-fix, dipole and localisation tables (about 5 looks), classical arms (3), the first model `run6` (4 scores),
the first stepper `s1` (6 scores), a rival check that led to dropping `s1` (1), and the registered recipe `s2` during seed 0 (6 scores), seeds 1 and 2 (6 each), and one check of `s2` against all seven rivals (lower on 20 of 20 cases against every one of them, and against the best of each case, at m = 3 and m = 6; the margin over the best rival is 0.26 and 0.49 mHa at m = 3, 0.16 and 0.29 at m = 6, published and stretched). The rival check changed the recipe: the
first stepper led the tuned rival by only 0.1 to 0.4 mHa, so the second one was built on top of that rival. Two runs of the first stepper (seeds 1 and 2) crashed on GPU memory and were abandoned
with that recipe. Development gains are therefore optimistic, and only the locked numbers count.

## Cost
RunPod RTX 5090 at $1.39 per hour. If the balance cannot cover the locked run and its backup, nothing is started.
