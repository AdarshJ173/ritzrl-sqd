"""Apply PREREGISTRATION_V9.md to the locked result files. Written and committed before the locked molecules were built.

python scripts/v10_verdict.py --test results/v10/locked_test.json --qstart results/v10/locked_qstart.json --big results/v10/locked_20.json --out results/v10/verdict.json"""
import argparse, glob, json
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--test", required=True); ap.add_argument("--qstart"); ap.add_argument("--big"); ap.add_argument("--out", required=True); a = ap.parse_args()
load = lambda f: sum((json.load(open(x))["rows"] for x in sorted(glob.glob(f))), []) if f else []  # noqa: E731
CONTEXT = {"no1", "pt2", "hb", "hb+asci", "no2", "no3"}


def judge(rows, m, seeds=None):
    """Model (mean over seeds) minus the rival with the lowest mean on these same rows, mHa; negative favours the model."""
    ks = [k for k in rows[0]["e"] if k.endswith(f":{m}")]; mod = [k for k in ks if k.startswith("ritzrl")]; riv = [k for k in ks if not k.startswith("ritzrl")]
    mod = mod if seeds is None else [mod[seeds]]
    means = {k: float(np.mean([(r["e"][k] - r["e"]["no1"]) * 1000 for r in rows])) for k in riv + mod}; best = min(riv, key=means.get)
    d = np.array([(np.mean([r["e"][k] for k in mod]) - r["e"][best]) * 1000 for r in rows]); mols = sorted({r["mol"] for r in rows})
    by = [d[[i for i, r in enumerate(rows) if r["mol"] == x]] for x in mols]; rng = np.random.default_rng(0)
    bs = [np.concatenate([by[j] for j in rng.integers(len(by), size=len(by))]).mean() for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5])
    w = int((d < -1e-6).sum())
    return dict(m=m, cases=len(d), molecules=len(mols), best_rival=best, mean_vs_best=float(d.mean()), ci=[float(lo), float(hi)], wins=w, share=w / len(d), median=float(np.median(d)), worst=float(d.max()),
                wins_by_rival={k: int(sum(np.mean([r["e"][j] for j in mod]) < r["e"][k] - 1e-9 for r in rows)) for k in riv},  # every rival arm on its own
                wins_vs_best_per_case=int(sum(np.mean([r["e"][j] for j in mod]) < min(r["e"][k] for k in riv) - 1e-9 for r in rows)),  # an oracle that picks the best rival for each case
                mean_vs_best_per_case=float(np.mean([(np.mean([r["e"][j] for j in mod]) - min(r["e"][k] for k in riv)) * 1000 for r in rows])),
                vs_safe=float(np.mean([(np.mean([r["e"][k] for k in mod]) - min(r["e"][k] for k in riv if k.startswith("safe"))) * 1000 for r in rows])), arm_means_vs_no1=means,
                sec_model=float(np.mean([[r["mid_sec"][k] for k in mod] for r in rows])), sec_rival=float(np.mean([r["mid_sec"][best] for r in rows])),
                solves_model=float(np.mean([[r["solves"][k] for k in mod] for r in rows])), solves_rival=float(np.mean([r["solves"][best] for r in rows])),
                passed=bool(d.mean() <= -0.10 and w / len(d) >= 0.70 and hi < 0))


T = load(a.test); Q = load(a.qstart); B = load(a.big); out = dict(P1=judge(T, 3), P2=judge(T, 6), S1={m: judge(T, m) for m in (1, 2)})
out["S2"] = {f: {m: judge([r for r in T if r["family"] == f], m) for m in (3, 6)} for f in "AB" if any(r["family"] == f for r in T)}
out["by_scale"] = {str(s): {m: judge([r for r in T if r["scale"] == s], m) for m in (3, 6)} for s in sorted({r["scale"] for r in T})}
out["S3"] = {j: {m: judge(T, m, j) for m in (3, 6)} for j in range(sum(k.startswith("ritzrl") and k.endswith(":3") for k in T[0]["e"]))}; out["S3_passed"] = all(v[m]["mean_vs_best"] < 0 for v in out["S3"].values() for m in (3, 6))
mm = lambda r, m: np.mean([v for k, v in r["e"].items() if k.startswith("ritzrl") and k.endswith(f":{m}")])  # noqa: E731
sh = float(np.mean([mm(r, 6) < r["e"]["no3"] - 1e-9 for r in T])); out["S4"] = dict(share_below_no3=sh, mean=float(np.mean([(mm(r, 6) - r["e"]["no3"]) * 1000 for r in T])), passed=sh >= 0.70)
out["context_vs_no1"] = {k: float(np.mean([(r["e"][k] - r["e"]["no1"]) * 1000 for r in T])) for k in T[0]["e"] if k in CONTEXT or k.endswith(":60")}
out["S5"] = {m: judge(Q, m) for m in (3, 6)} if Q else "not run"; out["S7"] = {m: judge(B, m) for m in (3, 6)} if B else "not run"
out["S6_seconds"] = {m: dict(model=judge(T, m)["sec_model"], rival=judge(T, m)["sec_rival"]) for m in (3, 6)}
# where the gain comes from: turning the orbitals alone (strings kept) and re-choosing strings after the turn
out["ablation"] = {m: dict(turn_only=float(np.mean([(np.mean([v for k, v in r["mid_e"].items() if k.startswith("ritzrl") and k.endswith(f":{m}")]) - r["e"]["no1"]) * 1000 for r in T])),
                           turn_and_rechoose=float(np.mean([(mm(r, m) - r["e"]["no1"]) * 1000 for r in T]))) for m in (1, 2, 3, 6)}
json.dump(out, open(a.out, "w"), indent=1)
show = lambda n, v: print(f"{n:12s} {'PASS' if v['passed'] else 'FAIL'}  mean {v['mean_vs_best']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] wins {v['wins']}/{v['cases']} vs {v['best_rival']} | best rival per case {v['mean_vs_best_per_case']:+.3f}, wins {v['wins_vs_best_per_case']} | vs safeguarded {v['vs_safe']:+.3f} | {v['sec_model']:.2f}s vs {v['sec_rival']:.2f}s")  # noqa: E731
show("P1 m=3", out["P1"]); show("P2 m=6", out["P2"]); [show(f"S1 m={m}", v) for m, v in out["S1"].items()]
for k in ("S2", "by_scale", "S3"):
    [show(f"{k} {f} m={m}", v) for f, g in out[k].items() for m, v in g.items()]
print("S3", out["S3_passed"], "S4", out["S4"]); [show(f"{k} m={m}", v) for k in ("S5", "S7") if isinstance(out[k], dict) for m, v in out[k].items()]
print("P1/P2 wins by rival", out["P1"]["wins_by_rival"], out["P2"]["wins_by_rival"]); print("context", out["context_vs_no1"]); print("ablation", out["ablation"])
