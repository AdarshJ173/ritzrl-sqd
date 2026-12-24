"""Starting strings from simulated quantum samples: LUCJ circuit from CCSD amplitudes, 10,000 shots, 5% independent bit flips,
configuration recovery, 40 most frequent strings (ritzrl.sqd, the same sampler as Tests 1 to 3 and 5). Simulated, not hardware.

python scripts/v10_qstart.py --part dev --scales 1.0 1.4 --norb 16 --out data/v9/qstart_dev16.pkl --workers 6"""
import argparse, json, os, pickle, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, ".")


def one(t):
    r, norb, scale, seed = t
    import numpy as np
    from pyscf import cc, gto, mcscf, scf, ao2mo
    from ritzrl import sqd
    from ritzrl.chem import ActiveSpace
    try:
        mol = gto.M(atom=[(s, [scale * v for v in x]) for s, x in zip(r["sym"], r["xyz"])], charge=r["charge"], basis="cc-pvdz", verbose=0)
        nel = min(5, r["nval"] // 2); mf = scf.RHF(mol); mf.conv_tol = 1e-10; mf.max_cycle = 100; mf.run()
        if not mf.converged:
            mf = scf.newton(mf).run()
        cas = mcscf.CASCI(mf, norb, 2 * nel); h1, ec = cas.get_h1eff(); h2 = ao2mo.restore(1, cas.get_h2eff(), norb); nc = cas.ncore
        my = cc.CCSD(mf, frozen=list(range(nc)) + list(range(nc + norb, mol.nao)) or None); my.max_cycle = 200; my.run()
        sp = ActiveSpace(r["name"], scale, norb, (nel, nel), h1, h2, float(ec), mf.mo_energy[nc:nc + norb], float(mf.e_tot), None, None, None, my.t1, my.t2)
        a, b = sqd.noisy_samples(sp, 10000, 0.05, seed=seed); _, strs, _ = sqd.sqd(sp, a, b, 40, seed=seed)
        # the active orbitals are stored too: the sampled strings only mean something in the orbitals they were sampled in
        x = np.einsum("xuv,up,vq->xpq", mol.intor_symmetric("int1e_r"), mf.mo_coeff[:, nc:nc + norb], mf.mo_coeff[:, nc:nc + norb])
        return dict(name=r["name"], formula=r["formula"], family=r["family"], scale=scale, norb=norb, nel=nel, h1=h1, h2=h2, x=x, ecore=float(ec),
                    e_hf=float(mf.e_tot), eps=np.array(mf.mo_energy[nc:nc + norb]), start=np.asarray(strs), ccsd_converged=bool(my.converged))
    except Exception as ex:
        return dict(dropped=f"{r['name']} x{scale}: {type(ex).__name__} {ex}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); ap.add_argument("--norb", type=int, default=16)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.4]); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--workers", type=int, default=6); a = ap.parse_args(); t0 = time.time()
    from multiprocessing import get_context
    rows = [r for r in json.load(open("data/w411/molecules.json"))["molecules"] if r["part"] == a.part]
    with get_context("spawn").Pool(a.workers) as p:
        out = p.map(one, [(r, a.norb, s, a.seed) for r in rows for s in a.scales], chunksize=1)
    ok = [o for o in out if "dropped" not in o]; pickle.dump(ok, open(a.out, "wb")); print("built", len(ok), f"{time.time()-t0:.0f}s")
    [print("dropped", o["dropped"]) for o in out if "dropped" in o]
