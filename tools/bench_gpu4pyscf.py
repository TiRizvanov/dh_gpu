"""Per-step timing of the GPU4PySCF double-hybrid gradient (local port branches).

    PYTHONPATH=<gpu4pyscf tree> python tools/bench_gpu4pyscf.py water16_def2svp_b2plyp [--repeat 3]

The system names, geometries and Cartesian bases are those of tools/systems.py,
so the PT2 steps compare one to one with dh_gpu (docs/problem.md step numbers):
1 metric, 2-3 B, 4 pair loop, 5 Gamma and gamma, 6-7 Y, 8 three-center and
9 two-center derivatives. The other steps are the SCF, the SCF gradient, the
Z-vector and the Fock and overlap derivative terms. Each step is synchronized
and timed separately; the median over --repeat runs after one warm-up run is
printed, in ms, with the PT2 energy and the gradient norm as a sanity check.
"""

import argparse
import statistics
import time

import cupy as cp
import numpy as np

import systems
from gpu4pyscf import dft, scf
from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt, int2c2e_ip1_per_atom
from gpu4pyscf.df.grad.rhf import _int3c2e_ip1_per_atom
from gpu4pyscf.grad import dfmp2 as dfmp2_grad
from gpu4pyscf.mp import dfmp2, dfmp2_addons, dfmp2_rdm


class Timer:
    def __init__(self):
        self.ms = {}

    def __call__(self, name, func, *args, **kwargs):
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        out = func(*args, **kwargs)
        cp.cuda.Device().synchronize()
        self.ms[name] = self.ms.get(name, 0.) + (time.perf_counter() - t0) * 1e3
        return out


def run(name, density_fit, frozen, fp32=False):
    method = systems.method_of(name)
    mol, auxmol = systems.build_molecule(name)
    nfrozen = systems.frozen_core(mol) if frozen else 0
    t = Timer()

    def scf_kernel():
        mf = scf.RHF(mol) if method.xc is None else dft.RKS(mol, xc=method.xc)
        if method.xc is not None:
            mf.grids.level = 3
        if density_fit:
            mf = mf.density_fit()
        mf.conv_tol = 1e-10
        mf.verbose = 0
        mf.kernel()
        return mf
    mf = t('SCF', scf_kernel)
    t('SCF gradient', lambda: mf.nuc_grad_method().kernel())

    mp = dfmp2.DFMP2(mf, frozen=nfrozen or None, auxbasis=auxmol)
    mp.c_os, mp.c_ss = method.c_os, method.c_ss
    masks = dfmp2_addons.mo_splitter_restricted(mp)
    act = np.where(masks[1])[0]
    vir = np.where(masks[2])[0]
    mo_coeff = cp.asarray(mp.mo_coeff)
    mo_energy = cp.asarray(mp.mo_energy)

    intopt = t('1 metric', lambda: Int3c2eOpt(mol, auxmol).build())
    j2c_decomp = t('1 metric', lambda: dfmp2_addons.get_j2c_decomp_gpu(
        mp, dfmp2_addons.get_j2c_bdiv(intopt), alg=mp.j2c_decomp_alg))

    def build_b():
        cderi = cp.empty((len(act), len(vir), auxmol.nao_cart()))
        cderi = dfmp2_addons.get_j3c_ovl_gpu_bdiv(mp, intopt, [mo_coeff[:,act]], [mo_coeff[:,vir]], [cderi])[0]
        return dfmp2_addons.decompose_j3c_gpu(mp, j2c_decomp, [cderi])[0]
    cderi = t('2-3 B', build_b)
    e_os, e_ss, gh, p_occ, p_vir = t('4 pair loop', dfmp2_rdm.pair_loop, cderi, mo_energy[act],
                                     mo_energy[vir], mp.c_os, mp.c_ss, fp32)

    def gammas():
        gam = dfmp2_rdm.solve_metric_transpose(j2c_decomp, gh)
        naux = gam.shape[2]
        gamma = dfmp2_rdm.solve_metric_transpose(
            j2c_decomp, gam.reshape(-1, naux).T.dot(cderi.reshape(-1, naux)))
        return dfmp2_rdm.sort_gamma(intopt, gam) + ((gamma + gamma.T) * .5,)
    gam, batch_size, gamma = t('5 Gamma, gamma', gammas)
    cderi = gh = None
    y_occ, y_vir = t('6-7 Y', dfmp2_rdm.get_y, intopt, mo_coeff, act, vir, gam, batch_size)

    # step 8 and 9 timed apart: get_grad_ns with the two-center part split off
    de_3c = t('8 3c derivatives', dfmp2_grad.get_grad_ns, intopt, mo_coeff, act, vir, gam,
              batch_size, cp.zeros_like(gamma))
    de_2c = t('9 2c derivatives', lambda: -4 * cp.asnumpy(int2c2e_ip1_per_atom(
        intopt.auxmol, intopt.auxmol.apply_C_mat_CT(gamma))))
    gam = None

    inter = {'e_os': e_os, 'e_ss': e_ss, 'p_occ': p_occ, 'p_vir': p_vir, 'y_occ': y_occ, 'y_vir': y_vir}
    p, w = t('Z-vector', dfmp2_rdm.relaxed_densities, mp, inter)

    def fock_overlap():
        p_ao = mo_coeff.dot(p).dot(mo_coeff.T)
        w_ao = mo_coeff.dot(w).dot(mo_coeff.T)
        mf_grad = mf.nuc_grad_method()
        g = mp.Gradients()
        de = cp.asnumpy(mf_grad._hcore_energy(p_ao, w_ao))
        return de + dfmp2_grad._veff_derivative(g, p_ao)
    de_fs = t('Fock, overlap terms', fock_overlap)
    de = de_3c + de_2c + de_fs
    return t.ms, mp.c_os * e_os + mp.c_ss * e_ss, de


PT2_STEPS = ['1 metric', '2-3 B', '4 pair loop', '5 Gamma, gamma', '6-7 Y', '8 3c derivatives', '9 2c derivatives']
OTHER_STEPS = ['SCF', 'SCF gradient', 'Z-vector', 'Fock, overlap terms']


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('system')
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--direct-scf', action='store_true', help='4-center SCF instead of density fitting')
    parser.add_argument('--no-frozen', action='store_true', help='correlate the core orbitals')
    parser.add_argument('--fp32', action='store_true', help="the pair loop with fp_type='FP32'")
    args = parser.parse_args()

    opts = (args.system, not args.direct_scf, not args.no_frozen, args.fp32)
    run(*opts)  # warm-up
    runs = [run(*opts) for _ in range(args.repeat)]
    med = {k: statistics.median(r[0][k] for r in runs) for k in runs[0][0]}
    gpus = cp.cuda.runtime.getDeviceCount()
    print(f'{args.system} ({"direct" if args.direct_scf else "DF"} SCF, {"FP32" if args.fp32 else "FP64"}, '
          f'{gpus} GPU{"s" if gpus > 1 else ""} {cp.cuda.runtime.getDeviceProperties(0)["name"].decode()}, '
          f'median of {args.repeat}, ms)')
    pt2 = sum(med[k] for k in PT2_STEPS)
    for k in PT2_STEPS:
        print(f'  {k:22s} {med[k]:10.1f}')
    print(f'  {"PT2 part":22s} {pt2:10.1f}')
    for k in OTHER_STEPS:
        print(f'  {k:22s} {med[k]:10.1f}')
    print(f'  {"total gradient":22s} {sum(med.values()):10.1f}')
    print(f'E_PT2 {runs[-1][1]:.12f}  |PT2 gradient| {np.abs(runs[-1][2]).max():.6e}')


if __name__ == '__main__':
    main()
