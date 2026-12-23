"""Copy a built data dir into the L1 pi gauge: space and sampler states rotated together (FCI energy unchanged).
  python scripts/v7_fixgauge.py data/v5r data/v5r_l1
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def best_angles(space, prs):
    from v7_gauge import l1, rot
    ang = np.zeros(len(prs))
    for step, half in ((2.0, 45.0), (0.1, 2.0)):
        for _ in range(3):
            for k in range(len(prs)):
                grid = ang[k] + np.radians(np.arange(-half, half, step))
                vals = []
                for t in grid:
                    a = ang.copy()
                    a[k] = t
                    vals.append(l1(space.h2, rot(space.norb, prs, a)))
                ang[k] = grid[int(np.argmin(vals))]
    return ang


def one(args):
    src, dst = args
    from v5_natorb import rotate
    from v6_sampler import rotate_state
    from v7_gauge import l1, pairs, rot
    with open(src, "rb") as f:
        d = pickle.load(f)  # built by v6_sampler.py on our own machine
    sp = d["space"]
    prs = pairs(sp)
    U = rot(sp.norb, prs, best_angles(sp, prs))
    new = rotate(sp, U)
    states = {k: rotate_state(sp, new, v, U) for k, v in d["states"].items()}
    with open(dst, "wb") as f:
        pickle.dump({"space": new, "states": states}, f)
    print(Path(src).name, "pairs", prs, "L1", round(l1(sp.h2, np.eye(sp.norb)), 4), "->",
          round(l1(sp.h2, U), 4), flush=True)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(one, [(p, dst / p.name) for p in sorted(src.glob("N2_*.pkl"))]))
