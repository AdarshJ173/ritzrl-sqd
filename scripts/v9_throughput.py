"""How many training items per second can the GPU do with P processes? python scripts/v9_throughput.py P seconds"""
import pickle, sys, time
sys.path.insert(0, ".")


def go(rank, q, sec):
    import torch
    torch.set_num_threads(1)
    from ritzrl.gpu import engine as E, frame as F
    data = pickle.load(open("data/v9/train.pkl", "rb"))[rank::37]; pol = F.make_policy("net", 48).cuda()
    n = 0; q.put("ready"); t0 = None
    while t0 is None or time.time() - t0 < sec:
        d = data[n % len(data)]; H = E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"])
        e, C, i = F.final_energy(H, 80); Hn, nn, A, _ = F.no_frame(H, C, i)
        loss, _ = F.reward_loss(Hn, pol(*F.features(Hn, nn, A)), 80); loss.backward()
        if t0 is None:
            t0 = time.time(); n = 0
        n += 1
    q.put(n / (time.time() - t0))


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method("spawn"); P = int(sys.argv[1]); q = mp.Queue()
    ps = [mp.Process(target=go, args=(r, q, float(sys.argv[2]))) for r in range(P)]; [p.start() for p in ps]
    r = [x for x in (q.get() for _ in range(2 * P)) if x != "ready"]; print("procs", P, "items/s", round(sum(r), 2))
