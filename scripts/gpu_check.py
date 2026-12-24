"""Check the GPU engine against PySCF: Ritz energy, PT2 scores, heat-bath scores, 1-RDM and orbital gradient."""
import sys, time
sys.path.insert(0, ".")
import numpy as np, torch
from ritzrl import pt2, heatbath
from ritzrl.gpu import engine as E, mols

m = mols.build("N2", 1.8, 12)
H = E.Ham(m["h1"], m["h2"], 5, "cuda", m["ecore"])


class S:
    norb, nelec, e_fci = 12, (5, 5), None
    h1, h2, ecore = m["h1"], m["h2"], m["ecore"]


sp = S()
t = time.time(); out, cost = E.grow(H, [80]); torch.cuda.synchronize(); print("grow 80", round(time.time() - t, 2), cost)
e, C, idx = out[80]
strs = H.T.strs[idx.cpu().numpy()]
e2, c2, s2, occ = pt2.solve(sp, strs)
print("Ritz", e, e2, "diff uHa", (e - e2) * 1e6)
pool, sc, _ = pt2.string_scores(sp, e2, c2, s2)
ext, sg, w1 = E.ext_scores(H, e, C, idx)
assert np.array_equal(pool, H.T.strs[ext.cpu().numpy()])
print("PT2 score max |diff| mHa", np.abs(sg.cpu().numpy() - sc).max(), "max score", sc.max())
cand, hb, _, _ = heatbath.hb_candidates(sp, c2, s2)
g, _ = E.hb_scores(H, C, idx)
print("heat-bath max |diff|", np.abs(g.cpu().numpy()[np.searchsorted(H.T.strs, cand)] - hb).max(), len(cand), int((g > 0).sum()))
g1, g2, er = E.rdms(H, C, idx); print("energy from RDM", (er - e) * 1e6, "uHa; trace", float(g1.trace()))
A = E.orb_grad(H, C, idx)
rng = torch.Generator().manual_seed(0); k = torch.randn(12, 12, dtype=torch.float64, generator=rng).cuda(); k = (k - k.T) * 1e-4
f = lambda s: float(E.ritz_energy(*(lambda R: (R.h1, R.h2))(H.rotated(torch.linalg.matrix_exp(s * k))), H.T, idx, C))  # noqa: E731
print("orbital gradient, numeric vs analytic", (f(1) - f(-1)) / 2, float((A * k).sum() / 2))
for n in (16,):
    m = mols.build("N2", 1.8, n); t = time.time(); H = E.Ham(m["h1"], m["h2"], 5, "cuda", m["ecore"]); H.pieces(); torch.cuda.synchronize()
    print("tables 16", round(time.time() - t, 2)); t = time.time(); o, c = E.grow(H, [80, 240]); torch.cuda.synchronize()
    print("grow 240 at 16 orbitals", round(time.time() - t, 2), c, [o[k][0] for k in o], "GB", torch.cuda.max_memory_allocated() / 1e9)
for K in (80, 240):
    t = time.time(); a = E.solve(H, o[K][2]); torch.cuda.synchronize(); print(K, "solve s", round(time.time() - t, 3), "vs grown", (a[0] - o[K][0]) * 1e6, "uHa")
