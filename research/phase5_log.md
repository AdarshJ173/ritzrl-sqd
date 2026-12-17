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
