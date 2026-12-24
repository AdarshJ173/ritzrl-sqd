"""Molecule builder for the frame tests. Valence active spaces: core orbitals frozen, `norb` lowest canonical orbitals
above them kept. No FCI is solved here; methods are compared by variational energy, and FCI is only added for reporting."""
from __future__ import annotations

import numpy as np
from pyscf import ao2mo, gto, mcscf, scf

# name -> (geometry of r, electrons kept, frozen core orbitals implied)
def _hxh(r, ang, x, h="H"):
    t = np.radians(ang / 2)
    return f"{x} 0 0 0; {h} 0 {r*np.sin(t):.8f} {r*np.cos(t):.8f}; {h} 0 {-r*np.sin(t):.8f} {r*np.cos(t):.8f}"


MOLS = {
    "N2": (lambda r: f"N 0 0 0; N 0 0 {r}", 10),
    "CO": (lambda r: f"C 0 0 0; O 0 0 {r}", 10),
    "HF": (lambda r: f"H 0 0 0; F 0 0 {r}", 8),
    "CH2": (lambda r: _hxh(r, 102.4, "C"), 6),
    "BH": (lambda r: f"B 0 0 0; H 0 0 {r}", 4),
    "NH3": (lambda r: f"N 0 0 0; H 0 {0.9270*r:.8f} {0.3750*r:.8f}; H {0.8028*r:.8f} {-0.4635*r:.8f} {0.3750*r:.8f};"
                      f" H {-0.8028*r:.8f} {-0.4635*r:.8f} {0.3750*r:.8f}", 8),
}


def build(name, r, norb, basis="cc-pvdz"):
    geo, ne = MOLS[name]
    mol = gto.M(atom=geo(r), basis=basis, verbose=0, symmetry=False)
    mf = scf.RHF(mol); mf.conv_tol = 1e-11; mf.run()
    if not mf.converged:
        mf = scf.newton(mf).run()
    cas = mcscf.CASCI(mf, norb, ne)
    h1, ecore = cas.get_h1eff(); h2 = ao2mo.restore(1, cas.get_h2eff(), norb)
    return dict(name=name, r=float(r), norb=norb, nel=ne // 2, h1=h1, h2=h2, ecore=float(ecore), basis=basis,
                eps=mf.mo_energy[cas.ncore:cas.ncore + norb].copy(), e_hf=float(mf.e_tot))
