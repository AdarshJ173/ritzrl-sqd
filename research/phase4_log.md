# Phase 4 log

Times are UTC, 2026-12-17.

## 09:15 Start
- Saved the verified v3 state at 29bd97b as branch `v3-baseline`. The proxy refuses tag pushes.
- Old held-out bonds 1.15/1.45/1.75/2.05/2.40 Å are development data from now on.

## 09:18 Diagnostics running on CPU (4 cores)
- `scripts/v4_diagnostics.py grow`: pt2, hb, and PT2 ranking restricted to heat-bath pools with 8, 32 and all parents. 3 bonds x 3 seeds, to 400 strings.
- Then a 5-seed hb/pt2 reproduction to 240 strings on all 5 bonds.
- Hypothesis: most of the hb-to-PT2 gap is candidate generation (strings outside the top-8 pool), not ranking.

## 09:20 First Arch E probe
- N2 1.75 Å, seed 0, 5% noise, 60 strings: PT2 growth 19.675 mHa. Fixed-size swap (drop 5 lightest, add top-5 PT2) 18.662 mHa. Same size, 1.01 mHa lower.
- Prior art: ASCI (1603.02686) and the refinement in 2612.20207 also keep a fixed-size set and drop old determinants. A swap step is not new by itself.

## 09:25 RunPod
- Balance $2.24 (prepaid). Pod c6pk8sc5r4zg2p EXITED. $0.69/h, so about 3.2 h of GPU left. No GPU used in Phase 4 yet.

## Reproduction caveat
- This machine's samples differ from the pod's: at 1.75 Å, seed 0, 80 strings, local hb 15.682 vs pod 15.56 mHa, local pt2 13.374 vs pod 13.30. e_fci identical. Local numbers are compared to local numbers only.
