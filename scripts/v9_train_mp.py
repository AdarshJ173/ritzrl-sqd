"""RitzRL frame policy, trained on public W4-11 geometries by several GPU worker processes.

Same reward and gradient as scripts/v9_train.py; workers hold the data and return gradients, the main process averages.
python scripts/v9_train_mp.py --train data/v9/train.pkl --dev data/v9/dev16.pkl --out results/v9/run2 --minutes 12 --procs 8"""
import argparse, json, os, pickle, sys, time
sys.path.insert(0, ".")
import numpy as np


def worker(rank, a, q_in, q_out):
    import torch
    torch.set_num_threads(1)
    from ritzrl.gpu import engine as E, frame as F
    train = pickle.load(open(a.train, "rb")); dev = pickle.load(open(a.dev, "rb")) if a.dev else []
    ham = lambda d: E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"])  # noqa: E731
    pol = F.make_policy(a.arch, a.hidden).cuda(); torch.cuda.set_per_process_memory_fraction(0.12)
    while True:
        msg = q_in.get()
        if msg is None:
            return
        kind, state, jobs = msg
        if state is not None:
            pol.load_state_dict({k: torch.tensor(v, device="cuda") for k, v in state.items()})
        if kind == "grad":
            pol.zero_grad(); info = []
            for j, T, K, chk in jobs:
                d = train[j]
                try:
                    H = F.apply(pol, ham(d), a.K0, T)
                    e0, C, idx = F.final_energy(H, a.K0)
                    Hn, n, A, _ = F.no_frame(H, C, idx)
                    k = pol(*F.features(Hn, n, A))
                    loss, (_, e, _, _) = F.reward_loss(Hn, k, K)
                    (loss / max(abs(e0 - d["e_hf"]), 0.02) * 100).backward()
                    info.append((e - F.final_energy(Hn, K)[0]) * 1000 if chk else float("nan"))
                except Exception as ex:
                    torch.cuda.empty_cache()
                    print("job failed", d["name"], d["scale"], ex, flush=True)
            q_out.put(([p.grad.cpu().numpy() if p.grad is not None else None for p in pol.parameters()], len(jobs), info))
        else:  # evaluation on development molecules
            for j, T, K, use in jobs:
                for attempt in range(20):  # the GPU is shared; wait for memory instead of dying
                    try:
                        e = F.final_energy(F.apply(pol if use else None, ham(dev[j]), a.K0, T), K)[0]; break
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache(); time.sleep(1 + rank % 3)
                q_out.put((j, T, K, use, e))
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--dev"); ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--per", type=int, default=2, help="jobs per worker per step"); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--hidden", type=int, default=48); ap.add_argument("--arch", default="pair")
    ap.add_argument("--K0", type=int, default=80); ap.add_argument("--K", type=int, nargs="+", default=[80])
    ap.add_argument("--evalK", type=int, nargs="+", default=[80]); ap.add_argument("--evalT", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--eval_every", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    import torch.multiprocessing as mp
    from ritzrl.gpu import frame as F
    mp.set_start_method("spawn", force=True)
    qi, qo = mp.Queue(), mp.Queue()
    ps = [mp.Process(target=worker, args=(r, a, qi, qo), daemon=True) for r in range(a.procs)]
    [p.start() for p in ps]
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    ntr = len(pickle.load(open(a.train, "rb"))); dev = pickle.load(open(a.dev, "rb")) if a.dev else []
    pol = F.make_policy(a.arch, a.hidden)
    if a.init:
        pol.load_state_dict(torch.load(a.init, map_location="cpu"))
    opt = torch.optim.Adam(pol.parameters(), lr=a.lr, betas=(0.9, 0.99))
    print("params", sum(p.numel() for p in pol.parameters()), "train states", ntr, "dev", len(dev), flush=True)
    st = lambda: {k: v.numpy().copy() for k, v in pol.state_dict().items()}  # noqa: E731
    t0 = time.time(); log = []; base = {}; step = 0

    def evaluate():
        jobs = [(j, T, K) for j in range(len(dev)) for T in a.evalT for K in a.evalK]
        need = [(*x, False) for x in jobs if x not in base] + [(*x, True) for x in jobs]
        s = st(); [qi.put(("eval", s, [x])) for x in need]; got = {}
        for _ in need:
            j, T, K, use, e = qo.get()
            (got if use else base).__setitem__((j, T, K), e)
        rows = [dict(mol=dev[j]["name"], scale=dev[j]["scale"], T=T, K=K, base=base[j, T, K], model=got[j, T, K]) for j, T, K in jobs]
        s = {}
        for T in a.evalT:
            for K in a.evalK:
                for sc in sorted({d["scale"] for d in dev}):
                    g = [(r["model"] - r["base"]) * 1000 for r in rows if (r["T"], r["K"], r["scale"]) == (T, K, sc)]
                    s[f"T{T} K{K} x{sc}"] = [round(float(np.mean(g)), 3), f"{sum(x < 0 for x in g)}/{len(g)}"]
        return s, rows

    while time.time() - t0 < a.minutes * 60:
        frac = (time.time() - t0) / (a.minutes * 60)
        rec = dict(step=step, sec=round(time.time() - t0, 1))
        if dev and step % a.eval_every == 0 and step:
            rec["dev"], rows = evaluate(); torch.save(pol.state_dict(), f"{a.out}/model_{step}.pt"); json.dump(rows, open(f"{a.out}/dev_{step}.json", "w"))
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 10) * (1 - 0.9 * frac)
        s = st(); chk = step % 10 == 0
        for _ in range(a.procs):
            qi.put(("grad", s, [(int(rng.integers(ntr)), int(rng.integers(0, 3)), int(rng.choice(a.K)), chk) for _ in range(a.per)]))
        tot = [torch.zeros_like(p) for p in pol.parameters()]; n = 0; gains = []
        for _ in range(a.procs):
            gr, m, info = qo.get(); n += m; gains += info
            for t, x in zip(tot, gr):
                if x is not None:
                    t += torch.tensor(x)
        for p, t in zip(pol.parameters(), tot):
            p.grad = t / n
        rec["gnorm"] = float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)); opt.step()
        if chk:
            rec["gain_mha"] = round(float(np.nanmean(gains)), 4)
        log.append(rec)
        if step % 20 == 0:
            torch.save(pol.state_dict(), f"{a.out}/last.pt")
        if chk or "dev" in rec:
            print(json.dumps(rec), flush=True); json.dump(dict(args=vars(a), log=log), open(f"{a.out}/train_log.json", "w"))
        step += 1
    torch.save(pol.state_dict(), f"{a.out}/model.pt")
    if dev:
        s, rows = evaluate(); json.dump(rows, open(f"{a.out}/dev_final.json", "w")); print("FINAL", step, json.dumps(s), flush=True)
    [qi.put(None) for _ in ps]


if __name__ == "__main__":
    main()
