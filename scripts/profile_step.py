"""Where does one training episode of the RitzRL stepper spend its time? One process, alone on the machine.

Prints wall seconds, CPU seconds and GPU-busy waits per episode step, then the costliest functions. --blocking asks CUDA to sleep
instead of spinning while it waits, which matters when there are more worker processes than CPU cores.
python scripts/profile_step.py --train data/v9/train.pkl --episodes 20"""
import argparse, cProfile, ctypes, io, json, pickle, pstats, sys, time
sys.path.insert(0, ".")
ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--episodes", type=int, default=20)
ap.add_argument("--states", type=int, default=6); ap.add_argument("--blocking", action="store_true"); ap.add_argument("--top", type=int, default=22); a = ap.parse_args()
if a.blocking:  # must happen before the CUDA context exists
    cu = ctypes.CDLL("libcuda.so.1"); assert cu.cuInit(0) == 0; dev = ctypes.c_int(); assert cu.cuDeviceGet(ctypes.byref(dev), 0) == 0
    assert cu.cuDevicePrimaryCtxSetFlags_v2(dev, 4) == 0  # CU_CTX_SCHED_BLOCKING_SYNC
import torch
from ritzrl.gpu import engine as E, frame as F, stepper as S
torch.set_num_threads(1)
data = pickle.load(open(a.train, "rb")); data = data[::max(1, len(data) // a.states)][:a.states]; T = []
for d in data:
    H = F.apply(None, E.Ham(d["h1"], d["h2"], d["nel"], "cuda", d["ecore"], d["x"]), 80, 1); e, C, idx = F.final_energy(H, 80); T.append((H, e, C, idx))
torch.manual_seed(0); pol = S.Stepper(64).cuda()


def episode(i, M=5):
    H, e, C, idx = T[i % len(T)]; s = S.State(E.Ham(H.h1, H.h2, H.nel, "cuda", H.ecore, H.x), e, C, idx)
    for _ in range(M):
        s, loss = S.step(pol, s, train=True); loss.backward()


episode(0); torch.cuda.synchronize()
w, c = time.perf_counter(), time.process_time()
for i in range(a.episodes):
    episode(i)
torch.cuda.synchronize(); n = 5 * a.episodes
print(json.dumps(dict(blocking=a.blocking, ms_wall_per_step=round((time.perf_counter() - w) / n * 1e3, 2), ms_cpu_per_step=round((time.process_time() - c) / n * 1e3, 2),
                      norb=sorted({x[0].T.norb for x in T}))), flush=True)
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA, torch.profiler.ProfilerActivity.CPU]) as p:
    episode(1); torch.cuda.synchronize()
k = p.key_averages(); print(json.dumps(dict(ms_gpu_kernels_per_step=round(sum(x.self_device_time_total for x in k) / 5e3, 2), gpu_calls_per_step=sum(x.count for x in k if x.key == "cudaLaunchKernel") // 5,
                                            waits_per_step=sum(x.count for x in k if x.key == "aten::_local_scalar_dense") // 5)), flush=True)
pr = cProfile.Profile(); pr.enable()
for i in range(a.episodes):
    episode(i)
pr.disable(); o = io.StringIO(); pstats.Stats(pr, stream=o).sort_stats("cumulative").print_stats(a.top); print("\n".join(x[:130] for x in o.getvalue().splitlines()[4:]))
