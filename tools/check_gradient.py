"""Check the analytic gradient of tools/dh_reference.py against finite differences.

Usage:
    python tools/check_gradient.py water1_def2svp_b2plyp [--step 5e-4] [--grid-level 3]

Central differences of the total energy E = E_SCF + c_os E_os + c_ss E_ss in
every Cartesian coordinate (6 natoms energy calculations), against the
analytic gradient: the SCF gradient (with grid response for a DFT reference)
plus dh_reference.pt2_gradient. With the default step the difference is the
finite-difference error, a few times 1e-8 hartree/bohr; measured with PySCF
2.14: water1_def2svp_mp2 4.4e-8, water1_def2svp_b2plyp 4.5e-8,
water2_def2svp_scsmp2 3.4e-8.
"""

import argparse
import time

import numpy as np

import dh_reference as ref
from systems import build_molecule, frozen_core, method_of


def total_energy(name, mol, coords, method, nfrozen, grid_level):
    atoms = [(mol.atom_symbol(i), coords[i]) for i in range(mol.natm)]
    mol_d, aux_d = build_molecule(name, atoms=atoms)
    mf = ref.run_scf(mol_d, method, conv_tol=1e-12, grid_level=grid_level)
    e_os, e_ss = ref.pt2_energy(mf, aux_d, nfrozen)
    return mf.e_tot + method.c_os * e_os + method.c_ss * e_ss


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="system name, e.g. water1_def2svp_b2plyp (keep it small)")
    parser.add_argument("--step", type=float, default=5e-4, help="displacement in bohr (default: 5e-4)")
    parser.add_argument("--grid-level", type=int, default=3, help="DFT grid level (default: 3)")
    args = parser.parse_args()

    mol, auxmol = build_molecule(args.name)
    method = method_of(args.name)
    nfrozen = frozen_core(mol)
    mf = ref.run_scf(mol, method, conv_tol=1e-12, grid_level=args.grid_level)

    start = time.perf_counter()
    inter = ref.pt2_intermediates(mf, auxmol, nfrozen, method.c_os, method.c_ss)
    analytic = ref.scf_gradient(mf, grid_response=True) + ref.pt2_gradient(mf, nfrozen, inter)
    t_analytic = time.perf_counter() - start

    start = time.perf_counter()
    x0 = mol.atom_coords()
    numeric = np.zeros_like(x0)
    for atom in range(mol.natm):
        for d in range(3):
            plus = x0.copy()
            minus = x0.copy()
            plus[atom, d] += args.step
            minus[atom, d] -= args.step
            numeric[atom, d] = (total_energy(args.name, mol, plus, method, nfrozen, args.grid_level) -
                                total_energy(args.name, mol, minus, method, nfrozen, args.grid_level)) / (2 * args.step)
    t_numeric = time.perf_counter() - start

    np.set_printoptions(precision=8, suppress=True)
    print(f"{args.name}: analytic gradient ({t_analytic:.1f} s)\n{analytic}")
    print(f"central differences, step {args.step} bohr ({t_numeric:.1f} s)\n{numeric}")
    print(f"max |analytic - numeric| = {np.abs(analytic - numeric).max():.2e} hartree/bohr")


if __name__ == "__main__":
    main()
