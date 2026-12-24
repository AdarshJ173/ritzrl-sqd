"""Train the RitzRL stepper. Starting states (natural orbitals, strings grown there) are built once per worker and reused.

python scripts/v10_train.py --train data/v9/train.pkl --dev data/v9/dev16.pkl --out results/v10/run1 --minutes 10 --procs 13"""
import argparse, json, os, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np


def worker(rank, a, q_in, q_out):
    import torch
    torch.set_num_threads(1)
    from ritzrl.gpu import engine as E, frame as F, stepper as S, orbopt
    torch.cuda.set_per_process_memory_fraction(0.14 if rank < a.dev_procs else 0.05)
    train = pickle.load(open(a.train, "rb"))[rank::a.procs]; dev = pickle.load(open(a.dev, "rb"))[rank::a.dev_procs] if rank < a.dev_procs else []  # few processes hold the large tables
    ham = lambda d: E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"])  # noqa: E731

    def start(d):
        for _ in range(20):
            try:
                H = F.apply(None, ham(d), a.K0, 1); e, C, idx = F.final_energy(H, a.K0)
                return dict(h1=H.h1, h2=H.h2, x=H.x, nel=H.nel, ecore=H.ecore, e=e, C=C, idx=idx, scale=max(abs(e - d["e_hf"]), 0.02))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); time.sleep(1)

    T = [start(d) for d in train]; torch.cuda.empty_cache(); q_out.put(("ready", len(T)))
    D = None; pol = S.Stepper(a.hidden).cuda(); rng = np.random.default_rng(1000 * a.seed + rank); base = {}
    H_of = lambda s: E.Ham(s["h1"], s["h2"], s["nel"], "cuda", s["ecore"], s["x"])  # noqa: E731
    while True:
        msg = q_in.get()
        if msg is None:
            return
        kind, state = msg
        pol.load_state_dict({k: torch.tensor(v, device="cuda") for k, v in state.items()})
        if kind == "grad":
            pol.zero_grad(); drop = []; n = 0
            for _ in range(a.per):
                s0 = T[rng.integers(len(T))]; s = S.State(H_of(s0), s0["e"], s0["C"], s0["idx"])
                try:
                    for t in range(a.M):
                        s, loss = S.step(pol, s, train=True); (loss / s0["scale"] * 100 * a.wt[min(t, len(a.wt) - 1)]).backward(); n += 1
                    drop.append((s.e - s0["e"]) * 1000)
                except Exception as ex:
                    torch.cuda.empty_cache(); print("episode failed", ex, flush=True)
            q_out.put(([p.grad.cpu().numpy() if p.grad is not None else None for p in pol.parameters()], n, drop))
        else:
            if D is None:
                D = [start(d) for d in dev]
            rows = []
            for d, s0 in zip(dev, D):
                H = H_of(s0); key = (d["name"], d["scale"])
                if key not in base:
                    base[key] = dict(no=F.final_energy(H, a.K0)[0])
                    for m in a.evalM:
                        c = dict(solves=0); r = orbopt.optimise(H, s0["e"], s0["C"], s0["idx"], steps=m, cost=c, max_solves=m, floor=0.01)
                        base[key][f"lbfgs{m}"] = F.final_energy(r[0], a.K0)[0]; base[key][f"lbfgs{m}_fixed"] = r[1]
                r = dict(base[key])
                for m in a.evalM:
                    b = S.run(pol, H, s0["e"], s0["C"], s0["idx"], m); r[f"step{m}"] = F.final_energy(b.H, a.K0)[0]; r[f"step{m}_fixed"] = b.e
                rows.append(dict(mol=d["name"], scale=d["scale"], **r))
            q_out.put(rows); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--procs", type=int, default=13); ap.add_argument("--per", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--hidden", type=int, default=64); ap.add_argument("--K0", type=int, default=80)
    ap.add_argument("--M", type=int, default=4); ap.add_argument("--wt", type=float, nargs="+", default=[1.0])
    ap.add_argument("--evalM", type=int, nargs="+", default=[1, 2, 3, 6]); ap.add_argument("--eval_every", type=float, default=100, help="seconds")
    ap.add_argument("--dev_procs", type=int, default=4); ap.add_argument("--note", default=""); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--init"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    import torch.multiprocessing as mp
    from ritzrl.gpu import stepper as S
    mp.set_start_method("spawn", force=True); qs = [mp.Queue() for _ in range(a.procs)]; qo = mp.Queue()
    ps = [mp.Process(target=worker, args=(r, a, qs[r], qo), daemon=True) for r in range(a.procs)]; [p.start() for p in ps]
    print("states", sum(qo.get()[1] for _ in ps), flush=True)
    torch.manual_seed(a.seed); pol = S.Stepper(a.hidden)
    if a.init:
        pol.load_state_dict(torch.load(a.init, map_location="cpu"))
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr, betas=(0.9, 0.99)); print("params", sum(p.numel() for p in pol.parameters()), flush=True)
    st = lambda: {k: v.numpy().copy() for k, v in pol.state_dict().items()}  # noqa: E731
    t0 = time.time(); step = 0; log = []; last = -1e9; hist = []

    def evaluate():
        s = st(); [q.put(("eval", s)) for q in qs]; rows = sum((qo.get() for _ in ps), []); out = {}
        for sc in sorted({r["scale"] for r in rows}):
            g = [r for r in rows if r["scale"] == sc]
            for k in g[0]:
                if k.startswith(("lbfgs", "step")) and not k.endswith("fixed"):
                    out[f"x{sc} {k}"] = round(float(np.mean([(r[k] - r["no"]) * 1000 for r in g])), 3)
            for m in a.evalM:
                out[f"x{sc} wins{m}"] = f"{sum(r[f'step{m}'] < r[f'lbfgs{m}'] - 1e-6 for r in g)}/{len(g)}"
        json.dump(rows, open(f"{a.out}/dev_{step}.json", "w")); return out

    while time.time() - t0 < a.minutes * 60:
        frac = (time.time() - t0) / (a.minutes * 60)
        if time.time() - last > a.eval_every:
            last = time.time(); print(json.dumps(dict(step=step, sec=round(time.time() - t0), dev=evaluate())), flush=True); torch.save(pol.state_dict(), f"{a.out}/last.pt")
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 20) * (0.5 * (1 + np.cos(np.pi * frac)) * 0.97 + 0.03)
        s = st(); [q.put(("grad", s)) for q in qs]; tot = [torch.zeros_like(p) for p in pol.parameters()]; n = 0
        for _ in ps:
            gr, m, dr = qo.get(); n += m; hist += dr
            for t, x in zip(tot, gr):
                if x is not None:
                    t += torch.tensor(x)
        for p, t in zip(pol.parameters(), tot):
            p.grad = t / max(n, 1)
        gn = float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)); opt.step(); step += 1
        if step % 25 == 0:
            rec = dict(step=step, sec=round(time.time() - t0), gnorm=round(gn, 3), drop_mha=round(float(np.mean(hist)), 3)); hist = []; log.append(rec)
            print(json.dumps(rec), flush=True); json.dump(dict(args=vars(a), log=log), open(f"{a.out}/train_log.json", "w"))
    torch.save(pol.state_dict(), f"{a.out}/model.pt"); print("FINAL", step, json.dumps(evaluate()), flush=True); [q.put(None) for q in qs]


if __name__ == "__main__":
    main()
