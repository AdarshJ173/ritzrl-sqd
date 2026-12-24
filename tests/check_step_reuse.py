"""The faster training step must give the same energies, losses and parameter gradients as the version it replaces.

python tests/check_step_reuse.py OLD_REPO data/v9/train.pkl   (OLD_REPO: a checkout from before the change). Times both, alternating."""
import importlib, json, pickle, sys, time
import torch

old_root, path = sys.argv[1:3]; torch.set_num_threads(1); mods = {}
for name, root in (("old", old_root), ("new", ".")):
    for k in [k for k in sys.modules if k.split(".")[0] == "ritzrl"]:
        del sys.modules[k]
    sys.path.insert(0, root); mods[name] = [importlib.import_module("ritzrl.gpu." + m) for m in ("engine", "frame", "stepper")]; sys.path.pop(0)
assert mods["old"][2].__file__ != mods["new"][2].__file__
data = pickle.load(open(path, "rb")); data = data[::len(data) // 6][:6]; res = {}; sec = dict(old=0.0, new=0.0); start = {}
for name, (E, F, S) in mods.items():
    torch.manual_seed(0); p = S.Stepper(64)
    with torch.no_grad():
        for w in p.parameters():
            w += 0.02 * torch.randn_like(w)  # away from the start, so every input matters
    p = p.cuda(); start[name] = (p, [])
    for d in data:
        H = F.apply(None, E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]), 80, 1); e, C, idx = F.final_energy(H, 80); start[name][1].append((H, e, C, idx))
for rep in range(3):
    for i in range(len(data)):
        for name, (E, F, S) in mods.items():
            p, T = start[name]; H, e, C, idx = T[i]; p.zero_grad(); torch.cuda.synchronize(); t = time.perf_counter()
            s = S.State(E.Ham(H.h1, H.h2, H.nel, "cuda", H.ecore, H.x), e, C, idx); es, ls = [], []
            for _ in range(5):
                s, loss = S.step(p, s, train=True); loss.backward(); es.append(s.e); ls.append(float(loss) + s.H.ecore)
            torch.cuda.synchronize(); sec[name] += time.perf_counter() - t; res[name, i] = (es, ls, torch.cat([w.grad.ravel() for w in p.parameters()]))
de = max(abs(x - y) for i in range(len(data)) for j in (0, 1) for x, y in zip(res["old", i][j], res["new", i][j])) * 1000
dg = max(float((res["old", i][2] - res["new", i][2]).norm() / res["old", i][2].norm()) for i in range(len(data)))
print(json.dumps(dict(max_energy_or_loss_difference_mha=de, max_relative_gradient_difference=dg, ms_per_step={k: round(v / (3 * len(data) * 5) * 1e3, 1) for k, v in sec.items()}, speedup=round(sec["old"] / sec["new"], 2))))
assert de < 1e-4 and dg < 1e-6
