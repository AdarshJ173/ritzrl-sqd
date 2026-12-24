# Phase 6 and 7: the locked run (2026-12-24)

Run once, 05:23 to 06:05 UTC, commit 2dee1c5, on a rented RTX 5090 pod (CPU work, 36 vCPU quota).
Command: `W=36 bash scripts/pod_v7.sh confirm`. Verdicts: `python scripts/v7_verdict.py results/v6/confirm`, bars as written in
PREREGISTRATION_V6.md and PREREGISTRATION_V7.md. Six new N2 bonds (1.05, 1.35, 1.65, 2.00, 2.35, 2.90 A), 5 independent simulated
draws each (3000 to 3004), CAS(10e,12o), errors against active-space FCI from the corrected three-root solver, mHa.

Raw files: Hugging Face dataset AAJ007/ritzrl-sqd-benchmarks, `runs/rtx5090-2026-12-24/v6/confirm/`. First 16 hex digits of sha256:
grid 3603533fd2c10f22, grid_singlet 7e24954a3d17e221, classical d029b7c24c72bc78, classical_singlet 302a20f1671f3ce4, grid_l1 32595092924a971b,
grid_l1_singlet f8b4c252c29581fb, verdicts.txt 0fd2f03705c6d28a.

## Departures from the plan
- The outer session script was stopped by hand one second after it had started this run. The run is a separate script and
  went on to its last line (V7_DONE). No result was looked at before that.
- Phase 9 training shared the machine from 05:27 on. Energies do not depend on that; the timings do, so no wall-clock number from this run is used.

## Primary tests
| Test | Result | Verdict |
|---|---|---|
| P1: singlet solves, 240 strings, NO+HB+ASCI against PT2 | -0.331 [95% -0.404, -0.255], lower on 5 of 6 bonds (the miss is 1.05 A) | PASS |
| P2: singlet, quantum (LUCJ) start against classical HF+singles+doubles start | -0.055 [-0.112, -0.003] | equivalent within the margin, as predicted |

## Secondary tests
| Test | Result | Verdict |
|---|---|---|
| S1: unconstrained 240-string solutions are spin-mixed at long bonds | NO+HB+ASCI <S2> 0.55 at 2.35 A, 2.65 at 2.90 A (0 for a singlet); 0.01 or less up to 2.00 A | PASS |
| S2: cost of spin purity at 2.35 A and beyond | +1.790 mHa | PASS |
| S3: LUCJ against uniform random strings, 240 | +0.026, -0.030 (unconstrained NO, PT2); -0.072, -0.010 (singlet) | equivalent, all four |
| S3: LUCJ against exact-ground-state samples, 240 | +0.017, +0.002; -0.033, -0.062 | equivalent, all four |
| S3: the same comparisons at 80 strings | between -6.0 and +5.3 with wide intervals | equivalence not shown, all eight |
| S4: asymmetric readout noise | -0.244 [-0.308, -0.170], 6 of 6 | PASS |
| S5: against qiskit-addon-sqd at 160 and 240 | 6 of 6 and 6 of 6 | PASS |
| S5: against PySCF selected CI near 240 | 5 of 6 (lost at 1.05 A: 0.225 against 0.179 with 268 strings) | PASS |

S6 has no line in the verdict script's output, so it is not claimed either way here.

Mean error at 240 strings, unconstrained and singlet: LUCJ start PT2 1.394 / 2.059, NO+HB+ASCI 1.209 / 1.728; uniform random start PT2
1.424 / 2.069, NO+HB+ASCI 1.183 / 1.799; HF+singles+doubles start PT2 1.415 / 2.067, NO+HB+ASCI 1.139 / 1.783.

## Phase 7
| Test | Result | Verdict |
|---|---|---|
| H7: orbitals from MP2 or CCSD can replace subspace natural orbitals, 240 strings | worse by 0.18 to 0.23 in all eight comparisons; intervals reach past the margin | UNRESOLVED (not shown), 8 of 8 |
| H7 at 160 | singlet MP2 orbitals worse by 0.375 [0.129, 0.679] (classical start) and 0.361 [0.111, 0.666] (LUCJ start) | WORSE twice, UNRESOLVED 6 times |
| H7 at 80 | between -0.4 and +4.3 | WORSE 3 times, UNRESOLVED 5 times |
| H8: the natural-orbital gain survives a fixed pi orientation | -0.256 [-0.447, -0.085], 6 of 6 (singlet -0.269 [-0.402, -0.131], 6 of 6) | PASS |
| H9: fixing the pi orientation alone improves PT2 | -0.152 [-0.246, -0.066] (singlet -0.143 [-0.222, -0.068]) | PASS |

In H8 the per-bond means are -0.008, -0.098, -0.193, -0.504, -0.629, -0.102 from 1.05 to 2.90 A, so the shortest bond is a tie in practice.

## Reading
- The natural-orbital gain is real as a true singlet and with the orbital angle fixed, but about 0.3 mHa, not more.
- At 240 strings it does not matter where the strings start: noisy simulated quantum samples, random strings, exact samples and
  a classical start agree within 0.08 mHa. This agrees with 2605.23697 and 2612.20207, which published it first.
- An arbitrary angle in the pi orbitals is worth about 0.15 mHa, half the size of the method gain, and is not usually reported.
