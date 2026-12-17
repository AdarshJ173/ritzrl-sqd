---
tags:
  - quantum-chemistry
  - sample-based-quantum-diagonalization
  - benchmark
pretty_name: RitzRL-SQD benchmarks
---

# RitzRL-SQD benchmarks

Every run behind the RitzRL-SQD study: a pre-registered test of whether a
learned configuration selector improves sample-based quantum diagonalization
(SQD) over classical selection rules. Each record is one SQD run against an
exact full-CI reference. Nothing here is simulated after the fact; the files
are the raw outputs copied off the RTX 5090 pod on 2026-12-17.

- Code, paper and data scripts: https://github.com/AdarshJ173/ritzrl-sqd
- Interactive explorer: https://adarshj173.github.io/ritzrl-sqd/
- Paper (IEEE format, with PDF): https://adarshj173.github.io/ritzrl-sqd/paper/
- Model weights: https://huggingface.co/AAJ007/ritzrl-sqd-selector
- Live demo: https://huggingface.co/spaces/AAJ007/ritzrl-sqd

## Folders

| Folder | Contents |
|---|---|
| `runs/rtx5090-2026-12-17/` | Tests 1 and 2: `matrix_n2.json` (1,358 runs, N2 / cc-pVDZ CAS(10e,12o)), `matrix_h2o.json` (402 runs, H2O 6-31G CAS(8e,10o)), `stats_n2.json` (paired statistics) |
| `runs/rtx5090-2026-12-17-amend3/` | Test 3 (Amendment 3): learned PT2-free proposer `rl3` vs equal-cost heat-bath CI. `a3_n2_80.json` (80 strings), `a3_budget_40_{8,12,20}_10.json` (120, 160, 240 strings), `a3_n2_16.json` (16 orbitals, CAS(10e,16o)), `hb_build.json`, and the trained `rl3_n2/` weights and log |
| `runs/rtx5090-2026-12-17-zeroshot/` | The frozen `rl3` applied with no retraining: `zs_c2h4.json` (ethylene torsion 0-90°, 125 runs) and `zs_formamide.json` (formamide C–N twist 0-90°, 100 runs) |

## Record schema

Each results file is JSON with `refs` (HF, CCSD and FCI energies per geometry),
`budget` (`K0,rounds,per_round`, e.g. `"40,4,10"` = 40 sampled strings plus 4
rounds of 10 = 80), `mean_traj`, optionally `cost_means`, and `records`:

| Field | Meaning |
|---|---|
| `mol` | `N2`, `N2_16`, `H2O`, `C2H4`, `FORMAMIDE` |
| `r` | bond length in Å, or torsion angle in degrees for C2H4 and formamide |
| `p` | sampling noise level (0.0, 0.02, 0.05); `null` for classical SCI |
| `seed` | sampling seed |
| `method` | `hb` heat-bath CI, `rl3` learned proposer, `pt2` PT2 selection, `sci` classical selected CI, `more_shots` plain SQD with more samples, plus `selector`/`generator` arms in Tests 1-2 |
| `e_fci` | exact full-CI energy (Ha) |
| `traj` | list of `[strings in subspace, energy (Ha), error vs FCI (mHa)]`, one entry per round |

The final error of a run is `traj[-1][2]` in mHa. `cost_means` gives the mean
seconds, candidates and matrix-element lookups per run for each method.

## Headline numbers (5% noise, mean error vs FCI in mHa)

N2 CAS(10e,12o), 80 strings, held-out bonds 1.15-2.4 Å: heat-bath CI 13.87,
rl3 14.93, PT2 12.60, plain SQD 22.16. Heat-bath and rl3 each use 63,840
lookups per run against 2,509,056 for PT2 (2.5%).

At 240 strings: rl3 2.56, heat-bath 2.70, PT2 1.81.

16 orbitals (CAS(10e,16o)), 80 strings, at 1.15 / 1.75 / 2.4 Å: heat-bath
23.3 / 52.0 / 82.0, PT2 20.2 / 47.5 / 73.8, rl3 22.2 / 51.3 / 140.2. Heat-bath
uses 149,600 lookups against 76,317,696 for PT2 (0.2%).

Ethylene and formamide (zero-shot): heat-bath CI is within 0.3 mHa of PT2 at
every angle.

## Reading the data

```python
import json
d = json.load(open("runs/rtx5090-2026-12-17-amend3/a3_n2_80.json"))
for rec in d["records"][:3]:
    print(rec["method"], rec["r"], rec["p"], rec["traj"][-1][2], "mHa")
```
