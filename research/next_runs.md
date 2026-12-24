# Plan for the next runs, after a top-up (written 24 December 2026)

Rates: RTX A5000 $0.27/h, RTX 5090 $1.39/h, setup about 4 minutes. Development molecules only; the locked set of Phase 9 has been used and is not touched again.
Costs marked * are estimates from the measured speeds in `research/speed_a5000.md`, not measurements.
Every pod gets an auto-stop, a backup after each run, and a list of its running processes before it is stopped.

| # | Run | Card | Time | Cost | Drop it when |
|---|---|---|---|---|---|
| 1 | The registered recipe, seed 0, with the faster step, 8 workers, until it has seen as many episodes as on the 5090 (14,756) | A5000 | 13 to 19 min* | $0.06 to $0.09* | after 2 minutes, if it runs below 13 episodes/s, which would mean the faster step gains nothing in a full run |
| 2 | The same with several molecules batched per process. Needs code first: pad to one size, batch the solve and the density matrices | A5000 | 5 min test* | $0.03* | if energies differ by more than 1e-6 mHa from run 1's step, or speed is less than 1.5 times run 1 |
| 3 | Train with 16-orbital molecules added, one seed, same episodes | A5000 | 30 to 60 min* | $0.14 to $0.27* | at the first two evaluations, if on 16-orbital development cases at 6 solves it is not at least 0.05 mHa better than the frozen seed 0 |
| 4 | Three seeds of the winner of run 3 | A5000 | 1.5 to 3 h* | $0.41 to $0.81* | if any seed is worse than the frozen model |
| 5 | Development check in 20 orbitals at 6 solves, the weak spot of Test 6 | 5090 | 15 min* | $0.35* | after 8 cases, if it does not beat the best rival on at least 5 |
| 6 | A new locked test on new molecules, registered first | 5090 | 30 min* | $0.70* | not started unless run 5 leads the best rival of each case by at least 0.10 mHa on average |

All six come to about $1.70 to $2.25*. Runs 1 to 3 decide whether the rest is worth it and cost under $0.40*.

What run 1 has to answer: does the 1.40 times faster step, measured with one worker, survive 8 workers sharing the GPU?
PS-SCI (arXiv:2612.38221) should be added as a rival before run 6, because it chooses strings better than heat-bath and ASCI may.
