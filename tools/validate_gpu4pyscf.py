"""Test matrix of the GPU4PySCF port against tools/dh_reference.py.

    PYTHONPATH=<gpu4pyscf tree> python tools/validate_gpu4pyscf.py [--quick]

For water with every combination of method (MP2, SCS-MP2, B2PLYP, a DSD-type
double hybrid), frozen core (off, on), AO type (spherical, Cartesian) and
basis (def2-SVP, def2-TZVP, cc-pVDZ with their RI auxiliary bases, and
def2-TZVP with an h shell added to the auxiliary basis of oxygen), the SCF
runs once on the CPU (dh_reference.run_scf) and the port gets the same
orbitals through mf.to_gpu(). Printed per case: the largest deviation of
each PT2 intermediate (gate 1e-8), of the complete gradient against
dh_reference (whose CPHF stops near 1e-7, see log_gpu4pyscf.txt), and the
translational invariance of the port's gradient. Exit status 1 if an
intermediate misses the gate.
"""

import argparse
import itertools
import sys
import types

import cupy as cp
import numpy as np
import pyscf
from pyscf.df.addons import make_auxmol

import dh_reference as ref
from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
from gpu4pyscf.grad import dfmp2 as dfmp2_grad
from gpu4pyscf.mp import dfmp2, dfmp2_addons, dfmp2_rdm

WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
METHODS = {
    'MP2': (None, 1.0, 1.0),
    'SCS-MP2': (None, 1.2, 1 / 3),
    'B2PLYP': ('0.53*HF + 0.47*B88, 0.73*LYP', 0.27, 0.27),
    # DSD-PBEP86-type coefficients (see log_gpu4pyscf.txt for their source), no dispersion
    'DSD-like': ('0.69*HF + 0.31*PBE, 0.44*P86', 0.52, 0.23),
}
BASES = {
    'def2-SVP': ('def2-svp', 'def2-svp-ri'),
    'def2-TZVP': ('def2-tzvp', 'def2-tzvp-ri'),
    'cc-pVDZ': ('cc-pvdz', 'cc-pvdz-ri'),
    'def2-TZVP+h': ('def2-tzvp', {'O': pyscf.gto.load('def2-tzvp-ri', 'O') + [[5, [1.1, 1.]]],
                                  'H': 'def2-tzvp-ri'}),
}
INTERMEDIATES = ('e_os', 'e_ss', 'p_occ', 'p_vir', 'y_occ', 'y_vir', 'grad_ns')


def run_case(method, frozen, cart, basis_name):
    xc, c_os, c_ss = METHODS[method]
    basis, auxbasis = BASES[basis_name]
    mol = pyscf.M(atom=WATER, basis=basis, cart=cart, verbose=0)
    auxmol = make_auxmol(mol, auxbasis)
    nfrozen = 1 if frozen else 0
    mf = ref.run_scf(mol, types.SimpleNamespace(xc=xc))
    r = ref.pt2_intermediates(mf, auxmol, nfrozen, c_os, c_ss)

    mp = dfmp2.DoubleHybrid(mf.to_gpu(), c_os, c_ss, frozen=nfrozen or None, auxbasis=auxmol)
    intopt = Int3c2eOpt(mol, auxmol).build()
    g = dfmp2_rdm.kernel(mp, with_gamma=True, intopt=intopt)
    masks = dfmp2_addons.mo_splitter_restricted(mp)
    act, vir = np.where(masks[1])[0], np.where(masks[2])[0]
    g['grad_ns'] = dfmp2_grad.get_grad_ns(intopt, mp.mo_coeff, act, vir, g['gam'],
                                          g['aux_batch_size'], g['gamma'])
    errs = {k: float(np.abs(cp.asnumpy(g[k]) - r[k]).max()) for k in INTERMEDIATES}

    grad = mp.Gradients()
    grad.cphf_conv_tol = 1e-10
    grad.grid_response = xc is not None
    grad.verbose = 0
    de = grad.kernel()
    de_ref = ref.pt2_gradient(mf, nfrozen, r) + ref.scf_gradient(mf, grid_response=xc is not None)
    return errs, float(np.abs(de - de_ref).max()), float(np.abs(de.sum(axis=0)).max()), mol.nao, auxmol.nao


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--quick', action='store_true', help='def2-SVP only')
    args = parser.parse_args()
    bases = ['def2-SVP'] if args.quick else list(BASES)
    worst = 0.
    print(f"{'case':42s} {'nao':>4s} {'naux':>5s} " + ' '.join(f'{k:>8s}' for k in INTERMEDIATES)
          + f" {'grad-ref':>9s} {'sum':>8s}")
    for basis_name, method, frozen, cart in itertools.product(bases, METHODS, (False, True), (False, True)):
        if basis_name == 'def2-TZVP+h' and cart:
            continue  # Cartesian h functions add nothing that the spherical case does not test
        errs, gerr, gsum, nao, naux = run_case(method, frozen, cart, basis_name)
        worst = max(worst, max(errs.values()))
        label = f"{basis_name} {method} {'fc' if frozen else 'all'} {'cart' if cart else 'sph'}"
        print(f'{label:42s} {nao:4d} {naux:5d} ' + ' '.join(f'{errs[k]:8.1e}' for k in INTERMEDIATES)
              + f' {gerr:9.1e} {gsum:8.1e}', flush=True)
    print(f'largest intermediate deviation {worst:.2e} (gate 1e-8):', 'PASS' if worst < 1e-8 else 'FAIL')
    sys.exit(0 if worst < 1e-8 else 1)


if __name__ == '__main__':
    main()
