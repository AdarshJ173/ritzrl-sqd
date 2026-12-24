"""What does the free per-molecule turn actually do? Prints the largest kappa entries beside every input the policy sees.
python scripts/v9_kappa.py --data data/v9/train.pkl --names n2:1.4"""
import argparse, pickle, sys
sys.path.insert(0, ".")
import torch
from ritzrl.gpu import engine as E, frame as F

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--names", nargs="+")
ap.add_argument("--norb", type=int, default=14); ap.add_argument("--steps", type=int, default=70); a = ap.parse_args()
data = pickle.load(open(a.data, "rb"))
for spec in a.names:
    nm, sc = spec.split(":"); d = [x for x in data if x["name"] == nm and x["scale"] == float(sc) and x["norb"] == a.norb][0]
    H = E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"])
    e0, C, idx = F.final_energy(H, 80); Hn, n, A, _ = F.no_frame(H, C, idx); odd, inv = F.features(Hn, n, A)
    eb = F.final_energy(Hn, 80)[0]
    free = torch.zeros_like(Hn.h1).requires_grad_(True); o = torch.optim.Adam([free], lr=0.02)
    for _ in range(a.steps):
        o.zero_grad(); loss, (_, e, _, _) = F.reward_loss(Hn, free - free.T, 80); loss.backward(); o.step()
    U = torch.linalg.matrix_exp((free - free.T).detach())
    print(nm, sc, "gain", round((e - eb) * 1000, 2), "occupations", [round(float(v), 3) for v in n], "same at new frame:")
    k = (free - free.T).detach(); iu = torch.triu_indices(*k.shape, 1); v = k[iu[0], iu[1]]; top = torch.argsort(-v.abs())[:16]
    J = torch.einsum("ppqq->pq", Hn.h2)
    for t in top:
        p, q = int(iu[0][t]), int(iu[1][t])
        # energy when only this one turn is made
        kk = torch.zeros_like(k); kk[p, q] = k[p, q]; kk[q, p] = -k[p, q]
        e1 = F.final_energy(Hn.rotated(torch.linalg.matrix_exp(kk)), 80)[0]
        print(f"  ({p:2d},{q:2d}) kappa {float(v[t]):+.3f} n {float(n[p]):.3f}/{float(n[q]):.3f} alone {(e1-eb)*1000:+.2f} mHa  features",
              " ".join(f"{float(x):+.4f}" for x in odd[:, p, q]))
