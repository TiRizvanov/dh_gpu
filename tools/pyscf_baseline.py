"""Time CPU codes on one exported system, for comparison with dh_gpu.

Usage:
    OMP_NUM_THREADS=<cores> python tools/pyscf_baseline.py water16_def2svp_b2plyp [--repeat 1]

Both timings use the orbitals in data/<name>/ (no SCF is timed):

    pyscf_dfmp2   PySCF's DF-MP2 energy, pyscf.mp.dfmp2 with the same RI basis:
                  what a PySCF user gets for E_PT2 today
    reference     tools/dh_reference.py pt2_intermediates: everything dh_gpu
                  computes, with NumPy (BLAS) and PySCF's integrals

PySCF itself has no DF-MP2 gradient, so 'reference' is the CPU baseline for
the full set of intermediates. PySCF's Linux build is multithreaded; report
CPU numbers from a Linux node.

With --gpu4pyscf it times GPU4PySCF's DF-MP2 energy (FP64) on the GPU instead,
after one warm-up run (needs gpu4pyscf, e.g. pip install gpu4pyscf-cuda12x).
"""

import argparse
import os
import time

import numpy as np
import pyscf
from pyscf import lib
from pyscf.mp import dfmp2

import dh_reference as ref
from finish_gradient import reference_state
from systems import BASIS_TAGS, build_molecule, frozen_core, method_of, parse_name


def best_time(run, repeat):
    times, result = [], None
    for _ in range(repeat):
        start = time.perf_counter()
        result = run()
        times.append(time.perf_counter() - start)
    return min(times), result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", help="system name, e.g. water16_def2svp_b2plyp")
    parser.add_argument("--data", default="data", help="data directory (default: data)")
    parser.add_argument("--repeat", type=int, default=1, help="timed repetitions, best is reported (default: 1)")
    parser.add_argument("--gpu4pyscf", action="store_true", help="time GPU4PySCF's DF-MP2 energy instead")
    args = parser.parse_args()

    mol, auxmol = build_molecule(args.name)
    method = method_of(args.name)
    nfrozen = frozen_core(mol)
    mf = reference_state(mol, method, os.path.join(args.data, args.name))
    auxbasis = BASIS_TAGS[parse_name(args.name)[1]][1]

    def run_pyscf():
        pt = dfmp2.DFMP2(mf, frozen=nfrozen)
        pt.with_df.auxbasis = auxbasis
        pt.verbose = 0
        pt.kernel(with_t2=False)
        return pt.e_corr

    def run_reference():
        return ref.pt2_intermediates(mf, auxmol, nfrozen, method.c_os, method.c_ss)

    print(f"{args.name}: nao {mol.nao}, naux {auxmol.nao}, PySCF {pyscf.__version__}, "
          f"{lib.num_threads()} threads, best of {args.repeat}")
    if args.gpu4pyscf:
        import cupy
        import gpu4pyscf
        from gpu4pyscf.mp import dfmp2 as gpu_dfmp2

        pt = gpu_dfmp2.DFMP2(mf, frozen=nfrozen, auxbasis=auxbasis)

        def run_gpu4pyscf():
            # The DF-MP2 driver alone: DFMP2.kernel would first recompute the SCF energy.
            e_corr = gpu_dfmp2.kernel(pt, mo_energy=pt.mo_energy, mo_coeff=pt.mo_coeff, mo_occ=pt.mo_occ,
                                      with_t2=False, fp_type="FP64")[0]
            cupy.cuda.Device().synchronize()
            return float(e_corr)

        run_gpu4pyscf()  # warm-up: CUDA context and kernel loading
        seconds, e_corr = best_time(run_gpu4pyscf, args.repeat)
        print(f"  gpu4pyscf_dfmp2 {seconds * 1000:9.1f} ms   E_os + E_ss {e_corr:.10f} "
              f"(GPU4PySCF {gpu4pyscf.__version__})")
        return
    seconds, e_corr = best_time(run_pyscf, args.repeat)
    print(f"  pyscf_dfmp2  {seconds * 1000:12.1f} ms   E_os + E_ss {e_corr:.10f}")
    seconds, inter = best_time(run_reference, args.repeat)
    print(f"  reference    {seconds * 1000:12.1f} ms   E_os + E_ss {inter['e_os'] + inter['e_ss']:.10f}, "
          f"max |grad_ns| {np.abs(inter['grad_ns']).max():.3e}")


if __name__ == "__main__":
    main()
