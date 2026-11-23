"""Complete the double-hybrid gradient from the results of dh_gpu or dh_cpu.

Usage:
    ./dh_gpu data/water4_def2svp_b2plyp --save out/water4
    python tools/finish_gradient.py water4_def2svp_b2plyp out/water4 [--data data]

Reads the PT2 intermediates written by --save and adds the remaining, cheap
terms with PySCF on the CPU (tools/dh_reference.py, pt2_gradient): Z-vector
(CPKS), relaxed and energy-weighted densities, one-electron and SCF-like
derivative terms, and the SCF gradient. The intermediates are in the MO
basis, so the reference state is rebuilt from data/<name>/mo_coeff.bin and
mo_energy.bin instead of a new SCF (orbital signs must match). Prints the
total gradient and compares it with data/<name>/ref_grad_total.bin when the
system was exported with --full.
"""

import argparse
import os

import numpy as np
from pyscf import dft, scf

import dh_reference as ref
from systems import build_molecule, frozen_core, method_of


def read_bin(path, shape):
    return np.fromfile(path, dtype="<f8").reshape(shape)


def reference_state(mol, method, data_dir, grid_level=3):
    """The exported SCF solution as a PySCF object, without running the SCF."""
    if method.xc is None:
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = method.xc
        mf.grids.level = grid_level
        mf.grids.build()
    nao = mol.nao
    mf.mo_coeff = read_bin(os.path.join(data_dir, "mo_coeff.bin"), (nao, -1))
    mf.mo_energy = read_bin(os.path.join(data_dir, "mo_energy.bin"), (-1,))
    mf.mo_occ = np.zeros(mf.mo_energy.size)
    mf.mo_occ[:mol.nelectron // 2] = 2.0
    mf.e_tot = mf.energy_tot(mf.make_rdm1())
    mf.converged = True
    return mf


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="system name, e.g. water4_def2svp_b2plyp")
    parser.add_argument("results", help="directory written by dh_gpu --save or dh_cpu --save")
    parser.add_argument("--data", default="data", help="data directory (default: data)")
    parser.add_argument("--out", help="also write the gradient there (natm x 3 raw float64)")
    args = parser.parse_args()

    data_dir = os.path.join(args.data, args.name)
    mol, _ = build_molecule(args.name)
    method = method_of(args.name)
    nfrozen = frozen_core(mol)
    mf = reference_state(mol, method, data_dir)
    nocc, nf, nact, nvir = ref.orbital_spaces(mf, nfrozen)
    nmo = nocc + nvir

    energies = dict(line.split() for line in open(os.path.join(args.results, "pt2_energy.txt")))
    inter = {
        "e_os": float(energies["e_os"]),
        "e_ss": float(energies["e_ss"]),
        "p_occ": read_bin(os.path.join(args.results, "p_occ.bin"), (nact, nact)),
        "p_vir": read_bin(os.path.join(args.results, "p_vir.bin"), (nvir, nvir)),
        "y_occ": read_bin(os.path.join(args.results, "y_occ.bin"), (nmo, nact)),
        "y_vir": read_bin(os.path.join(args.results, "y_vir.bin"), (nmo, nvir)),
        "grad_ns": read_bin(os.path.join(args.results, "grad_ns.bin"), (mol.natm, 3)),
    }
    e_pt2 = method.c_os * inter["e_os"] + method.c_ss * inter["e_ss"]
    grad = ref.scf_gradient(mf, grid_response=True) + ref.pt2_gradient(mf, nfrozen, inter)

    np.set_printoptions(precision=10, suppress=True)
    print(f"{args.name}: E = E_SCF + E_PT2 = {mf.e_tot:.10f} + {e_pt2:.10f} = {mf.e_tot + e_pt2:.10f} Ha")
    print(f"gradient (hartree/bohr)\n{grad}")
    if args.out:
        grad.astype("<f8").tofile(args.out)
    ref_path = os.path.join(data_dir, "ref_grad_total.bin")
    if os.path.exists(ref_path):
        err = np.abs(grad - read_bin(ref_path, grad.shape)).max()
        print(f"max |gradient - ref_grad_total.bin| = {err:.2e}")


if __name__ == "__main__":
    main()
