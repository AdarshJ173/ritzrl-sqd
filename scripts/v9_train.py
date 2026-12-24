"""Train the RitzRL frame policy with energy as the only signal, across several molecules, sizes and bond lengths.

Reward: the drop in Ritz energy at K strings against plain natural orbitals on the same state. Its exact gradient with
respect to the rotation comes from the Hellmann-Feynman theorem, so no reference energy or label is used.
States are on-policy: a state is what 0, 1 or 2 earlier applications of the current policy left behind.

python scripts/v9_train.py --out results/v9/run1 --minutes 12"""
import argparse, json, os, sys, time
sys.path.insert(0, ".")
from multiprocessing import get_context
import numpy as np

# name: (low r, high r); r is the bond that is stretched, Angstrom
TRAIN = {"N2": (1.0, 2.3), "CO": (1.02, 2.2), "HF": (0.85, 1.9), "NH3": (0.9, 1.7), "CH4": (1.0, 1.9), "BH3": (1.1, 2.0),
         "CH2": (1.0, 1.9), "NO+": (0.98, 2.0), "OH-": (0.88, 1.9)}
VAL = [("F2", 1.41, 14), ("F2", 1.9, 14), ("CN-", 1.18, 16), ("CN-", 1.8, 16), ("N2", 2.6, 16), ("CO", 1.4, 16)]


def _build(t):
    from ritzrl.gpu import mols
    try:
        return mols.build(*t)
    except Exception as ex:  # an SCF failure is dropped and named
        print("dropped", t, ex, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--n", type=int, default=240); ap.add_argument("--B", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-3); ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--K0", type=int, default=80); ap.add_argument("--K", type=int, nargs="+", default=[80])
    ap.add_argument("--norb", type=int, nargs="+", default=[10, 12, 14]); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vK", type=int, nargs="+", default=[80]); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    jobs = []
    for i in range(a.n):
        name = list(TRAIN)[i % len(TRAIN)]; lo, hi = TRAIN[name]
        jobs.append((name, round(float(rng.uniform(lo, hi)), 3), int(rng.choice(a.norb)), str(rng.choice(["cc-pvdz", "6-31g*"]))))
    vjobs = [(n, r, o, "cc-pvdz") for n, r, o in VAL]
    with get_context("spawn").Pool(a.workers) as p:
        data = [d for d in p.map(_build, jobs) if d]; val = p.map(_build, vjobs)
    import torch
    from ritzrl.gpu import engine as E, frame as F
    torch.manual_seed(a.seed)
    ham = lambda d: E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"])  # noqa: E731
    pol = F.FramePolicy(a.hidden).cuda(); opt = torch.optim.Adam(pol.parameters(), lr=a.lr)
    print("params", sum(p.numel() for p in pol.parameters()), "train", len(data), flush=True)
    t0 = time.time(); log = []; base = {}; step = 0

    def validate():
        out = []
        for i, d in enumerate(val):
            rec = {}
            for T in (1, 2):
                for K in a.vK:
                    if (i, T, K) not in base:
                        base[i, T, K] = F.final_energy(F.apply(None, ham(d), a.K0, T), K)[0]
                    if step:
                        rec[f"T{T}K{K}"] = round((F.final_energy(F.apply(pol, ham(d), a.K0, T), K)[0] - base[i, T, K]) * 1000, 3)
            out.append(rec)
        return out

    while time.time() - t0 < a.minutes * 60:
        frac = (time.time() - t0) / (a.minutes * 60)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 10) * (1 - 0.9 * frac)
        opt.zero_grad(); gains = []
        for j in rng.choice(len(data), a.B, replace=False):
            d = data[j]; H = ham(d)
            H = F.apply(pol, H, a.K0, int(rng.integers(0, 3)))
            e0, C, idx = F.final_energy(H, a.K0)
            Hn, n, A, _ = F.no_frame(H, C, idx)
            k = pol(*F.features(Hn, n, A)); K = int(rng.choice(a.K))
            loss, (_, e, _, _) = F.reward_loss(Hn, k, K)
            scale = max(abs(e0 - d["e_hf"]), 0.02)
            (loss / scale / a.B * 100).backward()
            eb = F.final_energy(Hn, K)[0] if step % 5 == 0 else float("nan")
            gains.append((e - eb) * 1000)
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        rec = dict(step=step, sec=round(time.time() - t0, 1), gain_vs_no_mha=float(np.mean(gains)))
        if step % 40 == 0:
            rec["val"] = validate(); torch.save(pol.state_dict(), f"{a.out}/model.pt")
        log.append(rec)
        if step % 5 == 0:
            print(json.dumps(rec), flush=True)
            json.dump(dict(args=vars(a), jobs=jobs, val=VAL, log=log), open(f"{a.out}/train_log.json", "w"))
        step += 1
    torch.save(pol.state_dict(), f"{a.out}/model.pt")
    print("FINAL", step, json.dumps(validate()), flush=True)


if __name__ == "__main__":
    main()
