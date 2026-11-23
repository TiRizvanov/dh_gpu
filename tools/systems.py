"""Test systems and methods shared by the export, reference and baseline scripts.

A system name has the form <molecule>_<basis>_<method>, for example
water16_def2svp_b2plyp. water<N> is N rigid water molecules on a cubic lattice
with 3.1 Angstrom spacing, filled in x, y, z order with z fastest (the same
clusters as the sgX project); any other molecule is the geometry in
tools/molecules/<molecule>.xyz (Angstrom). The basis tag selects an orbital basis and its
RI auxiliary basis; the method tag selects the reference (RHF or RKS with the
hybrid part of a double hybrid) and the two PT2 scaling factors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from pyscf import df, gto

# Orbital basis -> (PySCF name, RI auxiliary basis for the PT2 part).
BASIS_TAGS = {
    "def2svp": ("def2-svp", "def2-svp-ri"),
    "ccpvdz": ("cc-pvdz", "cc-pvdz-ri"),
}


@dataclass(frozen=True)
class Method:
    """E = E_SCF + c_os E_os + c_ss E_ss (dispersion corrections are not included).

    xc is None for a Hartree-Fock reference, otherwise the PySCF functional
    string of the hybrid (SCF) part of the double hybrid.
    """
    xc: str | None
    c_os: float
    c_ss: float
    reference: str


METHODS = {
    # Moller-Plesset: E_MP2 = E_os + E_ss.
    "mp2": Method(None, 1.0, 1.0, "Moller and Plesset 1934"),
    # Spin-component-scaled MP2, Grimme 2003, doi:10.1063/1.1569242.
    "scsmp2": Method(None, 6.0 / 5.0, 1.0 / 3.0, "Grimme 2003, doi:10.1063/1.1569242"),
    # B2PLYP, Grimme 2006, doi:10.1063/1.2148954: 53% HF and 47% B88 exchange,
    # 73% LYP correlation, 27% PT2.
    "b2plyp": Method("0.53*HF + 0.47*B88, 0.73*LYP", 0.27, 0.27, "Grimme 2006, doi:10.1063/1.2148954"),
}

# Water geometry in Angstrom (the PySCF example geometry, as in the sgX project).
WATER = [
    ("O", (0.0, 0.0, 0.1173)),
    ("H", (0.0, 0.7572, -0.4692)),
    ("H", (0.0, -0.7572, -0.4692)),
]
SPACING = 3.1


def water_cluster(n):
    side = 1
    while side**3 < n:
        side += 1
    sites = [(ix, iy, iz) for ix in range(side) for iy in range(side) for iz in range(side)][:n]
    atoms = []
    for ix, iy, iz in sites:
        for symbol, (x, y, z) in WATER:
            atoms.append((symbol, (x + SPACING * ix, y + SPACING * iy, z + SPACING * iz)))
    return atoms


MOLECULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "molecules")


def molecule_atoms(molecule):
    """Atoms in Angstrom: a water cluster for water<N>, else tools/molecules/<molecule>.xyz."""
    if molecule.startswith("water") and molecule[5:].isdigit():
        return water_cluster(int(molecule[5:]))
    with open(os.path.join(MOLECULES, molecule + ".xyz")) as f:
        lines = f.read().splitlines()
    return [(sym, (float(x), float(y), float(z)))
            for sym, x, y, z in (line.split() for line in lines[2:2 + int(lines[0])])]


def parse_name(name):
    """'water16_def2svp_b2plyp' -> ('water16', 'def2svp', 'b2plyp')."""
    parts = name.split("_")
    is_molecule = len(parts) == 3 and (
        (parts[0].startswith("water") and parts[0][5:].isdigit())
        or os.path.exists(os.path.join(MOLECULES, parts[0] + ".xyz")))
    if not is_molecule or parts[1] not in BASIS_TAGS or parts[2] not in METHODS:
        raise ValueError(f"unknown system '{name}': expected <molecule>_<basis>_<method>, molecule water<N> "
                         f"or a file in {MOLECULES}, basis one of {sorted(BASIS_TAGS)}, "
                         f"method one of {sorted(METHODS)}")
    return parts[0], parts[1], parts[2]


def build_molecule(name, atoms=None):
    """Molecule and RI auxiliary molecule of a system.

    cart=True: d and f shells have 6 and 10 Cartesian functions, so no
    spherical transformation is needed anywhere in the C++ code. The auxiliary
    molecule inherits cart from the molecule. atoms replaces the geometry
    (finite-difference checks); it is then in bohr.
    """
    molecule, basis_tag, _ = parse_name(name)
    basis, auxbasis = BASIS_TAGS[basis_tag]
    if atoms is None:
        mol = gto.M(atom=molecule_atoms(molecule), basis=basis, cart=True, unit="Angstrom", verbose=0)
    else:
        mol = gto.M(atom=atoms, basis=basis, cart=True, unit="Bohr", verbose=0)
    auxmol = df.addons.make_auxmol(mol, auxbasis)
    assert auxmol.cart, "the auxiliary basis must be Cartesian like the orbital basis"
    return mol, auxmol


def method_of(name):
    return METHODS[parse_name(name)[2]]


def frozen_core(mol):
    """Number of frozen core orbitals: 1s for Li-Ne, 1s2s2p for Na-Ar."""
    count = 0
    for z in mol.atom_charges():
        if z > 18:
            raise ValueError("frozen core is defined here for H to Ar only")
        count += 0 if z <= 2 else (1 if z <= 10 else 5)
    return count
