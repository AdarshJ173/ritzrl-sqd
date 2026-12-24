"""Phase 9 paper figure from the locked raw files (no other input).

usage: python scripts/paper_fig_phase9.py OUTDIR
"""
import glob, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = dict(rl="#CC3311", pt="#0072B2", hb="#E69F00", gr="#777777")
plt.rcParams.update({"font.size": 7.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
T = sum((json.load(open(f))["rows"] for f in sorted(glob.glob("results/v10/locked_test.*.json"))), [])
M = (1, 2, 3, 6); rel = lambda r, k: (r["e"][k] - r["e"]["no1"]) * 1000  # noqa: E731
model = lambda r, m: np.mean([rel(r, f"ritzrl{j}:{m}") for j in range(3)])  # noqa: E731
riv = sorted({k.split(":")[0] for k in T[0]["e"] if k.endswith(":3") and not k.startswith("ritzrl")})
mean = {k: [np.mean([rel(r, f"{k}:{m}") for r in T]) for m in M] for k in riv}
best = {m: min(riv, key=lambda k: mean[k][M.index(m)]) for m in M}
fig, ax = plt.subplots(1, 2, figsize=(3.5, 2.0))
ax[0].fill_between(M, [min(mean[k][i] for k in riv) for i in range(4)], [max(mean[k][i] for k in riv) for i in range(4)], color=C["gr"], alpha=0.25, lw=0, label="7 classical optimisers")
ax[0].plot(M, [np.mean([model(r, m) for r in T]) for m in M], "D-", color=C["rl"], ms=3, lw=1.2, label="frozen model")
long = np.mean([rel(r, "lbfgs01:60") for r in T]); ax[0].axhline(long, color=C["pt"], ls=":", lw=1, label="L-BFGS, up to 60")
ax[0].set_xlabel("extra solves"); ax[0].set_ylabel("mean energy (mHa)"); ax[0].set_xticks(M); ax[0].set_ylim(-1.6, 0.35)
for m, col, mk in ((3, C["rl"], "o"), (6, C["hb"], "s")):
    d = np.sort([model(r, m) - rel(r, f"{best[m]}:{m}") for r in T]); ax[1].plot(range(1, len(d) + 1), d, mk, ms=2, color=col, label=f"{m} extra solves")
ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("case, sorted"); ax[1].set_ylabel("model $-$ rival (mHa)")
for a in ax:
    a.legend(fontsize=5.8, frameon=False, loc="upper right" if a is ax[0] else "lower right", borderaxespad=0.1)
fig.tight_layout(pad=0.4, w_pad=0.8); fig.savefig(f"{sys.argv[1]}/phase9.pdf", bbox_inches="tight", pad_inches=0.02); print("best rivals", best)
