# Phase 5 log (UTC, 2026-12-17)

## 10:46 Start
- Aarav: "go all in" on Phase 5 with a pasted plan (Tracks A-E). Phase 4 held-out runs stay untouched
  and running on the pod. Budget: existing RunPod balance only (~$2.24, pod auto-stops 13:00).
- Numbers that plan quotes were checked against phase4_diagnostics.md and phase4_log.md. One label
  was wrong in our own files: the simulated noise is independent 5% bit-flip, not depolarising
  (fixed on main, 93af7d9).

## 10:52 Branches
- v4 preserved as `phase4-final` (93af7d9); Phase 5 work on `phase5`.

## 10:55 Pre-registration
- PREREGISTRATION_V5.md written and hashed before any confirmatory data; tests/test_v5_split.py
  passes (hash, bond separation, corpus guard).

## 10:50 Track A first probe started (local, 2.05 Å seed 0, P=64, signed vs incoherent)

## 11:01 Track C first pass: grow to 1.5x with PT2, prune back (pod, seed 0, dev bonds)
- Prune = drop the 10 lightest strings and re-solve until the target size, then a PT2 swap polish.
- 240 strings (grown to 360), bonds 1.15/1.45/1.75/2.05/2.40: PT2 growth 0.34/0.70/1.63/3.09/3.23 (mean 1.80);
  prune 0.35/0.71/1.65/3.14/3.25; prune+swap 0.35/0.70/1.65/3.04/3.18 (mean 1.78).
- 80 strings (grown to 120): PT2 3.60/6.94/13.43/16.70/18.68 (11.87); prune+swap 3.55/6.72/13.39/17.02/13.74 (10.88).
  All of the gain is at 2.40 Å (-4.94), the same place swaps found it.
- Reading: at 240 strings, a set grown well past the target and pruned lands back on PT2 growth's
  error. Two different searches now agree on ~1.78-1.80 mHa. Not yet a proof of a floor; block
  exchange and different starts are still untried. 2.40 Å at 80 strings is where greedy growth gets stuck.
- Raw: results/v5/raw/attain_s0.json on the pod (/workspace/p5).

## 11:01 Track A grid started on the pod (4 cores): sgn_8, sgn_16, sgnnum_64, inc_8, inc_16, incnum_16, 5 dev bonds, seed 0

## 11:06 Track E profile (local, 1 thread, N2 2.05 Å seed 0, growth 40 -> 240 strings)
- Heat-bath growth: 52.1 s total, of which Rayleigh-Ritz solves 48.6 s (Davidson sigma in pyscf
  selected_ci.contract_2e, 1,115 calls), heat-bath candidate generation ~1 s.
- PT2 growth: 67.7 s total: solves 52.0 s, PT2 scoring 14.8 s (dense direct_spin1.contract_2e, 23 calls).
- These growth runs use cold solves (ritzrl/pt2.py solve). Phase 4 measured warm vs cold at 240
  strings: 6.7 vs 17.5 s per solve.
- Consequence: at 12 orbitals the eigen-solve, not screening, sets wall-clock. Cutting screening
  to zero would save at most ~22% of PT2 growth's time. A real T4 speedup needs warm starts and fewer
  rounds (larger steps late), i.e. fewer and cheaper solves. Lookup savings alone do not buy time here.

## 11:06 Oracle (local, 1.75 Å seed 0, at 240 strings): exact one-round Ritz drop for all 552 outside strings (1,049 s)
- Spearman(PT2 score, exact drop) = 0.99987; top-10 by PT2 = top-10 by exact drop (0.177 mHa either way).
- The top-8 heat-bath pool holds 91.5% of the exact drop share, top-32 holds 99.3%.
- So greedy PT2 is greedy-exact here; any gain at 240 must come from non-greedy moves or another representation.
