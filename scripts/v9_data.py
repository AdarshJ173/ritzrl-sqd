"""Turn the public W4-11 geometries (GMTKN55 repository, CC-BY-4.0) into active-space Hamiltonians, with a fixed split.

SPLIT RULE, written before any model was trained on these molecules:
 1. Keep closed-shell singlets with 2 to 8 atoms and at least 6 valence electrons.
 2. Family B: any molecule with Al, Si, P, S or Cl. Nothing in this family is ever used for training or tuning.
 3. Family A (H, Be, B, C, N, O, F only) is split by molecular formula, so isomers never straddle the split. Formulas this
    project had already touched (USED) go to training. The rest are ordered by sha256("ritzrl-v9:" + formula): the first
    50% go to training, the next 15% to development, the rest to the locked test.
 4. The locked test is every family A test molecule plus the first 14 family B formulas in the same hash order.
 5. Active space: cc-pVDZ, RHF, min(5, valence pairs) highest occupied and the next orbitals up to `norb`.
 6. Geometries: as published, and with every distance scaled by 1.4 ("stretched"). RHF that does not converge is dropped
    and named; nothing else is dropped.

python scripts/v9_data.py split --src /root/public/g55/W4-11
python scripts/v9_data.py build --part train --norb 12 14 --scales 0.95 1.0 1.1 1.25 1.4 1.6 --out data/v9/train.pkl --workers 12"""
import argparse, hashlib, json, os, pickle, sys
sys.path.insert(0, ".")
from collections import Counter

Z = dict(H=1, He=2, Li=3, Be=4, B=5, C=6, N=7, O=8, F=9, Na=11, Mg=12, Al=13, Si=14, P=15, S=16, Cl=17)
VAL = dict(H=1, Be=2, B=3, C=4, N=5, O=6, F=7, Al=3, Si=4, P=5, S=6, Cl=7)
THIRD = {"Al", "Si", "P", "S", "Cl"}
USED = {"N2", "CO", "FH", "H2O", "C2H4", "H3N", "BH3", "CH4", "CH2", "F2", "BH", "CH3NO"}
FILE = "data/w411/molecules.json"


def formula(sym):
    c = Counter(sym); order = [k for k in ("C", "H") if k in c and "C" in c] + sorted(k for k in c if "C" not in c or k not in ("C", "H"))
    return "".join(k + (str(c[k]) if c[k] > 1 else "") for k in order)


def split(src):
    rows, skipped = [], []
    for d in sorted(os.listdir(src)):
        f = f"{src}/{d}/struc.xyz"
        if not os.path.exists(f):
            continue
        rd = lambda n: (open(f"{src}/{d}/{n}").read().strip() or "0") if os.path.exists(f"{src}/{d}/{n}") else "0"  # noqa: E731
        txt = open(f).read(); n = int(txt.split()[0]); lines = txt.splitlines()[2:2 + n]
        sym = [ln.split()[0].capitalize() for ln in lines]; xyz = [[float(x) for x in ln.split()[1:4]] for ln in lines]
        nv = sum(VAL[s] for s in sym) - int(rd(".CHRG"))
        if int(rd(".UHF")) or nv % 2 or not 2 <= n <= 8 or nv < 6:
            skipped.append(d); continue
        fm = formula(sym)
        rows.append(dict(name=d, formula=fm, sym=sym, xyz=xyz, charge=int(rd(".CHRG")), nval=nv,
                         family="B" if THIRD & set(sym) else "A", sha256=hashlib.sha256(txt.encode()).hexdigest()))
    key = lambda f: hashlib.sha256(("ritzrl-v9:" + f).encode()).hexdigest()  # noqa: E731
    fa = sorted({r["formula"] for r in rows if r["family"] == "A"} - USED, key=key)
    a, b = round(0.5 * len(fa)), round(0.65 * len(fa))
    part = {f: "train" for f in USED}; part.update({f: "train" for f in fa[:a]}); part.update({f: "dev" for f in fa[a:b]})
    part.update({f: "test" for f in fa[b:]})
    fb = sorted({r["formula"] for r in rows if r["family"] == "B"}, key=key)
    part.update({f: "test" if i < 14 else "unused" for i, f in enumerate(fb)})
    for r in rows:
        r["part"] = part[r["formula"]]
    json.dump(dict(source="https://github.com/grimme-lab/GMTKN55", subset="W4-11", licence="CC-BY-4.0",
                   reference="Karton, Daon, Martin, Chem. Phys. Lett. 510, 165 (2011); Goerigk et al., PCCP 19, 32184 (2017)",
                   commit=os.popen(f"git -C {src} rev-parse HEAD").read().strip(), skipped=skipped, molecules=rows),
              open(FILE, "w"), indent=1)
    for p in ("train", "dev", "test", "unused"):
        print(p, len([r for r in rows if r["part"] == p]), " ".join(r["name"] for r in rows if r["part"] == p))
    print("skipped", len(skipped))


def one(t):
    r, norb, scale = t
    import numpy as np
    from pyscf import ao2mo, gto, mcscf, scf
    try:
        mol = gto.M(atom=[(s, [scale * v for v in x]) for s, x in zip(r["sym"], r["xyz"])], charge=r["charge"], basis="cc-pvdz", verbose=0)
        nel = min(5, r["nval"] // 2)
        if mol.nao < mol.nelectron // 2 - nel + norb:
            return dict(dropped=f"{r['name']} x{scale}: only {mol.nao} orbitals")
        mf = scf.RHF(mol); mf.conv_tol = 1e-10; mf.max_cycle = 100; mf.run()
        if not mf.converged:
            mf = scf.newton(mf).run()
        if not mf.converged:
            return dict(dropped=f"{r['name']} x{scale}: RHF did not converge")
        cas = mcscf.CASCI(mf, norb, 2 * nel); h1, ec = cas.get_h1eff(); h2 = ao2mo.restore(1, cas.get_h2eff(), norb)
        ca = mf.mo_coeff[:, cas.ncore:cas.ncore + norb]
        x = np.einsum("xuv,up,vq->xpq", mol.intor_symmetric("int1e_r"), ca, ca)
        return dict(name=r["name"], formula=r["formula"], family=r["family"], scale=scale, norb=norb, nel=nel, h1=h1, h2=h2, x=x,
                    ecore=float(ec), e_hf=float(mf.e_tot), eps=np.array(mf.mo_energy[cas.ncore:cas.ncore + norb]))
    except Exception as ex:
        return dict(dropped=f"{r['name']} x{scale}: {type(ex).__name__} {ex}")


def build(a):
    from multiprocessing import Pool
    rows = [r for r in json.load(open(FILE))["molecules"] if r["part"] == a.part and (not a.names or r["name"] in a.names)]
    jobs = [(r, n, s) for r in rows for n in a.norb for s in a.scales]
    with Pool(a.workers) as p:
        out = p.map(one, jobs, chunksize=1)
    ok = [o for o in out if "dropped" not in o]
    os.makedirs(os.path.dirname(a.out), exist_ok=True); pickle.dump(ok, open(a.out, "wb"))
    print("built", len(ok), "sha256", hashlib.sha256(open(a.out, "rb").read()).hexdigest())
    for o in out:
        if "dropped" in o:
            print("dropped", o["dropped"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["split", "build"]); ap.add_argument("--src")
    ap.add_argument("--part"); ap.add_argument("--norb", type=int, nargs="+"); ap.add_argument("--scales", type=float, nargs="+")
    ap.add_argument("--names", nargs="+", help="only these molecules of the part"); ap.add_argument("--out"); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    split(a.src) if a.cmd == "split" else build(a)
