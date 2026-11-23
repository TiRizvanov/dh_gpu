"""Export test systems from PySCF into data/<name>/ for the C++ code.

Usage:
    python tools/export_system.py water1_def2svp_mp2 water16_def2svp_b2plyp [--out data] [--full]

For each system this runs the converged reference (RHF, or RKS with the hybrid
part of the double hybrid), computes the RI-PT2 intermediates with
tools/dh_reference.py and writes:

    system.txt       sizes, method, energies, atoms (key value lines)
    basis.txt        orbital basis shells, normalization folded into the coefficients
    auxbasis.txt     RI auxiliary basis shells, same format
    mo_coeff.bin     nao x nmo MO coefficients C (columns are orbitals)
    mo_energy.bin    nmo orbital energies
    ref_p_occ.bin    nact x nact unrelaxed PT2 density, active occupied block
    ref_p_vir.bin    nvir x nvir unrelaxed PT2 density, virtual block
    ref_y_occ.bin    nmo x nact Lagrangian intermediate Y_pi
    ref_y_vir.bin    nmo x nvir Lagrangian intermediate Y_pa
    ref_grad_ns.bin  natm x 3 three- and two-center derivative-integral terms of the gradient

With --full also the complete analytic gradients (CPKS, minutes for water16):

    ref_grad_pt2.bin    natm x 3 gradient of c_os E_os + c_ss E_ss
    ref_grad_total.bin  natm x 3 gradient of the double hybrid (SCF part with grid response)

All .bin files are raw little-endian float64 in row-major (C) order. Energies
are checked against PySCF's own DF-MP2 code on the same orbitals.
"""

import argparse
import os
import time

import numpy as np
import pyscf
from pyscf import gto
from pyscf.mp import dfmp2

import dh_reference as ref
from systems import BASIS_TAGS, build_molecule, frozen_core, method_of, parse_name

# libcint multiplies s and p functions by these angular factors (CINTcommon_fac_sp).
# Folding them into the coefficients leaves one formula for every shell.
SP_FACTOR = {0: 0.282094791773878143, 1: 0.488602511902919921}
LMAX = 2       # orbital basis, src/common.h
LMAX_AUX = 3   # auxiliary basis, src/common.h


def export_shells(mol, lmax):
    """Split PySCF shells into shells with one contraction each.

    With the returned coefficients a Cartesian function of the shell is
        phi(r) = x^lx y^ly z^lz * sum_p c_p exp(-a_p |r - center|^2),
    (x, y, z) = r - center, functions of a shell in PySCF order.
    """
    ao_loc = mol.ao_loc_nr()
    shells = []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l > lmax:
            raise SystemExit(f"shell {ib} has l = {l}; the C++ code supports l <= {lmax} for this basis")
        nprim, nctr = mol.bas_nprim(ib), mol.bas_nctr(ib)
        ptr = mol._bas[ib, gto.PTR_COEFF]
        coeffs = mol._env[ptr:ptr + nprim * nctr].reshape(nctr, nprim) * SP_FACTOR.get(l, 1.0)
        ncart = (l + 1) * (l + 2) // 2
        for ic in range(nctr):
            shells.append({
                "l": l,
                "atom": mol.bas_atom(ib),
                "center": mol.bas_coord(ib),
                "offset": ao_loc[ib] + ic * ncart,
                "exps": mol.bas_exp(ib),
                "coeffs": coeffs[ic],
            })
    return shells


def write_basis(path, shells, what):
    with open(path, "w") as out:
        out.write(f"# {what}, one block per shell:\n")
        out.write("#   shell <l> <nprim> <offset> <atom> <x> <y> <z>\n")
        out.write("#   <exponent> <coefficient>   (nprim lines)\n")
        out.write("# phi(r) = x^lx y^ly z^lz * sum_p c_p exp(-a_p |r - center|^2), bohr\n")
        for sh in shells:
            x, y, z = sh["center"]
            out.write(f"shell {sh['l']} {len(sh['exps'])} {sh['offset']} {sh['atom']} "
                      f"{x:.17g} {y:.17g} {z:.17g}\n")
            for e, c in zip(sh["exps"], sh["coeffs"]):
                out.write(f"  {e:.17g} {c:.17g}\n")


def write_bin(path, array):
    np.ascontiguousarray(array, dtype="<f8").tofile(path)


def export(name, out_dir, full):
    t_start = time.perf_counter()
    mol, auxmol = build_molecule(name)
    method = method_of(name)
    _, basis_tag, method_tag = parse_name(name)
    nfrozen = frozen_core(mol)
    shells = export_shells(mol, LMAX)
    aux_shells = export_shells(auxmol, LMAX_AUX)

    mf = ref.run_scf(mol, method)
    nocc, nf, nact, nvir = ref.orbital_spaces(mf, nfrozen)
    t_scf = time.perf_counter()

    inter = ref.pt2_intermediates(mf, auxmol, nfrozen, method.c_os, method.c_ss)
    e_pt2 = method.c_os * inter["e_os"] + method.c_ss * inter["e_ss"]
    t_inter = time.perf_counter()

    # Cross-check the energy against PySCF's DF-MP2 on the same orbitals.
    pt = dfmp2.DFMP2(mf, frozen=nfrozen)
    pt.with_df.auxbasis = BASIS_TAGS[basis_tag][1]
    pt.verbose = 0
    pt.kernel(with_t2=False)  # the energy only: the amplitudes would not fit in memory for large systems
    pyscf_check = abs(inter["e_os"] + inter["e_ss"] - pt.e_corr)

    path = os.path.join(out_dir, name)
    os.makedirs(path, exist_ok=True)
    if full:
        g_pt2 = ref.pt2_gradient(mf, nfrozen, inter)
        g_total = ref.scf_gradient(mf, grid_response=True) + g_pt2
        write_bin(os.path.join(path, "ref_grad_pt2.bin"), g_pt2)
        write_bin(os.path.join(path, "ref_grad_total.bin"), g_total)
    t_full = time.perf_counter()

    with open(os.path.join(path, "system.txt"), "w") as out:
        out.write("# Written by tools/export_system.py. Units: bohr and hartree.\n")
        out.write("# E = e_scf + c_os e_os + c_ss e_ss; pyscf_dfmp2_check = |e_os + e_ss - PySCF DFMP2 e_corr|\n")
        out.write(f"name {name}\n")
        out.write(f"basis {BASIS_TAGS[basis_tag][0]}\n")
        out.write(f"auxbasis {BASIS_TAGS[basis_tag][1]}\n")
        out.write(f"method {method_tag}\n")
        out.write(f"xc {method.xc.replace(' ', '') if method.xc else 'none'}\n")
        out.write(f"c_os {method.c_os:.17g}\n")
        out.write(f"c_ss {method.c_ss:.17g}\n")
        out.write(f"natoms {mol.natm}\n")
        out.write(f"nao {mol.nao}\n")
        out.write(f"naux {auxmol.nao}\n")
        out.write(f"nmo {mf.mo_coeff.shape[1]}\n")
        out.write(f"nocc {nocc}\n")
        out.write(f"nfrozen {nf}\n")
        out.write(f"nshells {len(shells)}\n")
        out.write(f"naux_shells {len(aux_shells)}\n")
        out.write(f"e_scf {mf.e_tot:.12f}\n")
        out.write(f"e_os {inter['e_os']:.15f}\n")
        out.write(f"e_ss {inter['e_ss']:.15f}\n")
        out.write(f"e_pt2 {e_pt2:.15f}\n")
        out.write(f"e_total {mf.e_tot + e_pt2:.12f}\n")
        out.write(f"pyscf_dfmp2_check {pyscf_check:.3e}\n")
        out.write(f"full_gradient {1 if full else 0}\n")
        out.write(f"pyscf_version {pyscf.__version__}\n")
        for z, (x, y, w) in zip(mol.atom_charges(), mol.atom_coords()):
            out.write(f"atom {z} {x:.17g} {y:.17g} {w:.17g}\n")
    write_basis(os.path.join(path, "basis.txt"), shells, f"orbital basis {BASIS_TAGS[basis_tag][0]}")
    write_basis(os.path.join(path, "auxbasis.txt"), aux_shells, f"auxiliary basis {BASIS_TAGS[basis_tag][1]}")
    write_bin(os.path.join(path, "mo_coeff.bin"), mf.mo_coeff)
    write_bin(os.path.join(path, "mo_energy.bin"), mf.mo_energy)
    write_bin(os.path.join(path, "ref_p_occ.bin"), inter["p_occ"])
    write_bin(os.path.join(path, "ref_p_vir.bin"), inter["p_vir"])
    write_bin(os.path.join(path, "ref_y_occ.bin"), inter["y_occ"])
    write_bin(os.path.join(path, "ref_y_vir.bin"), inter["y_vir"])
    write_bin(os.path.join(path, "ref_grad_ns.bin"), inter["grad_ns"])

    print(f"{name}: nao {mol.nao}, naux {auxmol.nao}, occ {nocc} (frozen {nf}), vir {nvir}, "
          f"E_PT2 {e_pt2:.10f}, PySCF check {pyscf_check:.1e}; SCF {t_scf - t_start:.1f} s, "
          f"intermediates {t_inter - t_scf:.1f} s" + (f", full gradient {t_full - t_inter:.1f} s" if full else "")
          + f" -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", help="systems such as water16_def2svp_b2plyp (see tools/systems.py)")
    parser.add_argument("--out", default="data", help="output directory (default: data)")
    parser.add_argument("--full", action="store_true", help="also write the complete analytic gradients")
    args = parser.parse_args()
    for name in args.names:
        export(name, args.out, args.full)


if __name__ == "__main__":
    main()
