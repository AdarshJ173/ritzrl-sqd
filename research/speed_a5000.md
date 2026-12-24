# RTX A5000 against RTX 5090 for daily experiments (24 December 2026)

Development data only. No locked molecule and no registered weight was used, except that the frozen seed 0 model was timed on development cases.
Both pods are secure-cloud RunPod: RTX 5090 at $1.39/h with 36 vCPU, RTX A5000 at $0.27/h with 9 vCPU (Xeon Gold 6342). Same image, torch 2.8, CUDA MPS on, one thread per worker.
Raw files: `results/a5000/`.

## Same energies
Frozen seed 0 model and two rivals on 5 development cases (shard 0/4 of the 20): the largest difference between the cards in any energy is 0.0055 mHa.
Median seconds per case, whole pipeline: 0.60 against 0.52 (3 extra solves), 0.71 against 0.61 (6 extra solves).

## Training
Recipe of PREREGISTRATION_V9.md, seed 0. One optimiser step uses 2 episodes per worker, so steps are not comparable between worker counts and episodes are.

| card | workers | time | steps | episodes/s between evaluations | episodes per dollar |
|---|---|---|---|---|---|
| RTX 5090 | 14 | 7 min | 527 | 40 | 104,000 |
| RTX A5000 | 14 | 7 min | 116 | 9.5 | 126,000 |
| RTX A5000 | 8 | 1.7 min | 64 | 13.3 | 178,000 |
| RTX A5000 | 5 | 1.7 min | 82 | 10.9 | 145,000 |

- Episodes/s is read from the training log between two lines with no evaluation in between (25 steps), so it is good to about 10%.
- 14 workers on 9 vCPU fight for the CPU: about 7.8 cores busy and the GPU near 57%. With 8 workers the GPU reads 90% or more, so the card itself becomes the limit.
- The 7-minute A5000 model is weaker because it saw 4.5 times fewer steps: -1.02 mHa at 3 solves on published geometries against -1.24 for the 5090 seed 0.

## Where a step spends its time (one worker alone, A5000)
69 ms per step, of which 51 ms is GPU kernels; 1,744 kernel launches and 27 waits for a number on the CPU. The CPU thread spins during all of it.
Three separate passes built the same density matrices: once for the occupations, once for the orbital gradient, once more inside the training loss. Asking CUDA to sleep instead of spin made a step slower (86 ms).

## A faster step with the same numbers
The energy is linear in the integrals, so the density matrices of the new state give both the loss and its exact gradient. `ritzrl/gpu/stepper.py` now computes them once.
`tests/check_step_reuse.py` compares the two versions on 6 training molecules, 5 steps each: energies and losses agree to 3e-11 mHa, parameter gradients are identical, 82.9 against 59.2 ms per step (1.40 times faster, measured while a CPU job was running).
The locked Phase 9 numbers were produced by the earlier version, at the commits named in the registration.

## Side result: the N2 references in 16 orbitals, on the GPU
The PySCF recheck of these three references (19 million determinants each) was cut off twice by a pod stopping: on the 5090 pod at 07:05 UTC, and here, where it had no geometry done after 15 minutes on 9 vCPU.
`scripts/audit_n2_16_gpu.py` is a separate block Davidson solver, single precision first and double precision to finish. It repeats two 12-orbital cases that PySCF had already rechecked (1.15 and 3.00 A) to 5e-8 mHa.
In 16 orbitals the stored reference minus this solver is 0.000000 mHa at 1.15 A, 0.000000 at 1.75 A and 0.000748 at 2.40 A, in 45, 99 and 75 seconds. All three lowest states are singlets (<S^2> below 1e-8).
Its first run failed for lack of GPU memory because the vector storage was regrown at every step; the storage is now fixed. Raw file: `results/audit/references_n2_16_gpu.json`.
