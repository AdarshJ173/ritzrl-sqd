"""Sanity check before judging training: can the policy overfit ONE molecule, and how close does it get to per-molecule
orbital optimisation? Development or training molecules only.

python scripts/v9_overfit.py --data data/v9/train.pkl --names n2:1.4 co:1.0 --steps 80 --out results/v9/overfit.json"""
import argparse, json, os, pickle, sys, time
sys.path.insert(0, ".")
import torch
from ritzrl.gpu import engine as E, frame as F, orbopt

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--names", nargs="+", required=True)
ap.add_argument("--steps", type=int, default=80); ap.add_argument("--lr", type=float, default=1e-2); ap.add_argument("--K", type=int, default=80)
ap.add_argument("--arch", default="net"); ap.add_argument("--norb", type=int, default=14); ap.add_argument("--out", required=True); a = ap.parse_args()
data = pickle.load(open(a.data, "rb")); res = []
for spec in a.names:
    nm, sc = spec.split(":"); d = [x for x in data if x["name"] == nm and x["scale"] == float(sc) and x["norb"] == a.norb][0]
    torch.manual_seed(0); H = E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]); t0 = time.time()
    e0, C, idx = F.final_energy(H, a.K); Hn, n, A, _ = F.no_frame(H, C, idx); f = F.features(Hn, n, A)
    eb = F.final_energy(Hn, a.K)[0]; best, _ = orbopt.alternate(Hn, a.K, rounds=3)
    pol = F.make_policy(a.arch, 48).cuda(); opt = torch.optim.Adam(pol.parameters(), lr=a.lr); tr = []
    free = torch.zeros_like(Hn.h1).requires_grad_(True); ofree = torch.optim.Adam([free], lr=0.02); trf = []
    for _ in range(a.steps):
        opt.zero_grad(); loss, (_, e, _, _) = F.reward_loss(Hn, pol(*f), a.K); (loss * 100).backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step(); tr.append((e - eb) * 1000)
        ofree.zero_grad(); loss, (_, e, _, _) = F.reward_loss(Hn, free - free.T, a.K); loss.backward(); ofree.step(); trf.append((e - eb) * 1000)
    rec = dict(mol=nm, scale=float(sc), optimised=(best[1] - eb) * 1000, policy=tr, free_kappa=trf, sec=time.time() - t0)
    res.append(rec); json.dump(res, open(a.out, "w"))
    print(nm, sc, "vs NO+HB+ASCI, mHa: optimised", round(rec["optimised"], 2), "policy", [round(x, 2) for x in tr[::10]], "min", round(min(tr), 2),
          "free kappa", [round(x, 2) for x in trf[::10]], "min", round(min(trf), 2), f"{rec['sec']:.0f}s", flush=True)
