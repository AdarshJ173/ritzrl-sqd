"""Molecular Hamiltonians and exact reference energies (PySCF).

Every molecule is reduced to an active space (norb orbitals, nelec electrons)
so FCI is exact and cheap enough to verify every SQD energy against.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pyscf import ao2mo, cc, fci, gto, mcscf, scf

# name -> (geometry builder, basis, n active electrons, n active orbitals)
MOLECULES = {
    "N2": (lambda r: f"N 0 0 0; N 0 0 {r}", "cc-pvdz", 10, 12),
    "N2_16": (lambda r: f"N 0 0 0; N 0 0 {r}", "cc-pvdz", 10, 16),  # zero-shot size transfer, 4368 strings per spin
    "H2O": (
        lambda r: f"O 0 0 0; H 0 {r*np.sin(np.radians(52.25)):.6f} {r*np.cos(np.radians(52.25)):.6f};"
        f" H 0 {-r*np.sin(np.radians(52.25)):.6f} {r*np.cos(np.radians(52.25)):.6f}",
        "6-31g", 8, 10,
    ),
    "LiH": (lambda r: f"Li 0 0 0; H 0 0 {r}", "sto-3g", 2, 5),
    "H2": (lambda r: f"H 0 0 0; H 0 0 {r}", "sto-3g", 2, 2),
}


@dataclass
class ActiveSpace:
    name: str
    r: float
    norb: int
    nelec: tuple[int, int]
    h1: np.ndarray
    h2: np.ndarray  # 4-index, chemist notation, restored symmetry
    ecore: float
    mo_energy: np.ndarray  # active-space orbital energies
    e_hf: float
    e_ccsd: float | None
    e_fci: float
    fci_vec: np.ndarray | None = field(default=None, repr=False)
    t1: np.ndarray | None = field(default=None, repr=False)
    t2: np.ndarray | None = field(default=None, repr=False)


def build(name: str, r: float, with_fci_vec: bool = False) -> ActiveSpace:
    geo, basis, ne, norb = MOLECULES[name]
    mol = gto.M(atom=geo(r), basis=basis, unit="Angstrom", verbose=0, symmetry=False)
    mf = scf.RHF(mol).run()
    if not mf.converged:
        mf = scf.newton(mf).run()
    cas = mcscf.CASCI(mf, norb, ne)
    h1, ecore = cas.get_h1eff()
    h2 = ao2mo.restore(1, cas.get_h2eff(), norb)
    nelec = (ne // 2, ne // 2)
    ncore = cas.ncore
    mo_e = mf.mo_energy[ncore : ncore + norb]

    # HF energy inside the active space = energy of the closed-shell determinant
    occ = np.arange(ne // 2)
    e_hf = ecore + 2 * h1[occ, occ].sum() + sum(
        2 * h2[i, i, j, j] - h2[i, j, j, i] for i in occ for j in occ
    )

    # CCSD restricted to the same active space (frozen core + frozen virtuals)
    frozen = list(range(ncore)) + list(range(ncore + norb, mol.nao))
    e_cc, t1, t2 = None, None, None
    try:
        mycc = cc.CCSD(mf, frozen=frozen or None)
        mycc.max_cycle = 200
        mycc.run()
        t1, t2 = mycc.t1, mycc.t2  # used as circuit parameters even if unconverged
        if mycc.converged:
            e_cc = float(mycc.e_tot)
    except Exception:  # CCSD can fail to converge at stretched bonds; that is a result
        pass

    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-10
    e_fci, vec = solver.kernel(h1, h2, norb, nelec, ecore=ecore)
    return ActiveSpace(
        name, r, norb, nelec, h1, h2, ecore, mo_e, float(e_hf), e_cc, float(e_fci),
        vec if with_fci_vec else None, t1, t2,
    )
