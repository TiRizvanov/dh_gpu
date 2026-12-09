# GPU4PySCF port of the RI-MP2 / double-hybrid gradient: report

Local clone of GPU4PySCF, five stacked branches on upstream master
c9eea22a (earlier heads tagged `*-on-6cf69ba` and `*-on-1d216e2c`); heads cfbb7fe7,
b6576631, 6ac05482, a3b800bc, a20a0ba7 after the cleanup of 2026-11-26 (before it
f7187c3d, 979b933e, 7bf0f216, 83e7843a; the suites below were repeated on the new heads
in job 7410 with the same result for every test). Every number
below is in `log_gpu4pyscf.txt` with its job id; the per-branch review against
PySCF's PR-review template is `docs/gpu4pyscf_port_review.md`.

## Branches

| branch | adds | tests (new) |
|---|---|---|
| `pt2-grad-1-int3c2e-ip1` | `_int3c2e_ip1_per_atom`: the `sum_ejk_int3c2e_ip1` driver of `_jk_energy_per_atom` with a stated contract (step 8); J/K results unchanged | FD of `aux_e2` (AO and aux parts, sph/cart, f/g AOs, h aux shell), invariance, batches; `int2c2e_ip1_per_atom` normalization |
| `pt2-grad-2-rdm1` | `DFMP2.c_os/c_ss`, `make_rdm1(relaxed=False)`, `mp/dfmp2_rdm.py` (pair loop, Gamma, Y), `lib/mp` amplitude kernel (gpu_compat.h) | density vs `dfmp2_native`; Y vs FD of orbital rotations; eig metric; f, g, h functions |
| `pt2-grad-3-rhf-gradients` | relaxed density (Z-vector), `DFMP2.Gradients()` (`grad/dfmp2.py`) for direct and DF RHF references, DF exchange route at the rank of D0, example | FD + invariance (MP2, SCS-MP2 frozen core, DF reference; Cartesian SCS-MP2 as `_high_cost`); relaxed density vs `dfmp2_native`; DF route vs pair route (sph/cart, low memory) |
| `pt2-grad-4-double-hybrid` | `DoubleHybrid(mf, c_os, c_ss)` on RKS: hybrid / range-separated exchange, XC terms, grid response of the reference; example | FD + invariance: B2PLYP, CAM-B3LYP on H1; as `_high_cost` a DSD-type (c_os != c_ss) and CAM-B3LYP on all coordinates |
| `pt2-grad-5-fp32-host-b` | `fp_type='FP32'` for the two O(N^5) products; B, Gh, Gamma in pinned host memory (`force_outcore`, automatic when needed); pair loop split over GPUs | FP32 vs FP64; host loop in blocks vs GPU loop; outcore vs in-core; multi-GPU loop vs one GPU |

Suites: the per-PR CI selection (`-m 'not slow and not benchmark and not special'
-k 'not _high_cost'`) on df, mp, grad and tdscf, master and every branch (job 7403,
V100, PySCF 2.14, libxc 0.9.0 as the single-GPU CI job): master 507 passed, branches
1 to 5 509, 513, 518, 520, 523; branch 5 against master with PySCF 2.8, scipy 1.17,
libxc 0.8.1 (the multi-GPU CI job's pins): 519 against 503 passed. Junit diff: 2, 6,
11, 13, 17 new tests, all passing except the multi-GPU test (skipped on one GPU); no
existing test changes status. The one failure (a PCM test) is the same on master:
the test node has no Fortran, so no solvent library. The 17 new tests take 148 s on
the V100 (slowest 25.0 s; master's slowest 32.9 s). ruff 0.15 with the lint job's
settings reports nothing on any head.

## Test matrix (`tools/validate_gpu4pyscf.py`, 56 cases)

Water; MP2, SCS-MP2, B2PLYP, DSD-like (0.69 HF + 0.31 PBE, 0.44 P86, c_os 0.52,
c_ss 0.23, no dispersion); frozen core off/on; spherical/Cartesian; def2-SVP,
def2-TZVP (f AO, g aux), cc-pVDZ, def2-TZVP with an h (l = 5) auxiliary shell.

- Intermediates (e_os, e_ss, P_occ, P_vir, Y_occ, Y_vir, grad_ns) against
  `tools/dh_reference.py`: largest deviation 8.9e-12 (gate 1e-8).
- Complete gradient against the reference: within 4.1e-8; the reference's CPHF stops
  7e-8 from the exact Z-vector, the port's 7e-9 (explicit solve on water).
- Central finite differences (in-repo tests): 3.5e-8 to 4.4e-8 at a 5e-4 bohr step.
- Translational invariance: 1e-13 (RHF); 1e-8 at grid level 3 for RKS, falling to
  4.9e-11 at level 9 (PT2 XC terms without grid response, as GPU4PySCF's TDDFT).
- Not gated by FD: P86 correlation, whose SCF gradient alone misses FD by about 1e-5.

## Timings (V100, node gpu2, ms)

PT2 part against dh_gpu, same job, Cartesian def2-SVP / def2-SVP-RI, B2PLYP:

| system | dh_gpu | port | port pair loop | dh_gpu pair loop |
|---|---|---|---|---|
| water16 | 579 | 894 | 449 | 446 |
| water32 | 14 942 | 16 014 | 13 874 | 13 584 |
| caffeine | 124 | 399 | 64 | 67 |

The pair loop matches; the remaining gap (water32 7 percent, under 10) is fixed host
work in reused GPU4PySCF code (Int3c2eOpt screening about 0.1 s, the bdiv B builder,
int2c2e setup), which dominates small systems. FP32: pair loop 1.55x (water16),
1.73x (water32); gradient changes 1.8e-9, 1.5e-8. On the H200, FP32 is slower (below).

Complete double-hybrid gradient per step (DF RKS reference, grid level 3):

| system | SCF | SCF grad | PT2 part | Z-vector | Fock, overlap | total |
|---|---|---|---|---|---|---|
| water16 | 2 870 | 1 054 | 894 | 3 477 | 1 676 | 9 970 |
| rwater16 | 3 194 | 1 106 | 899 | 3 872 | 1 690 | 10 762 |
| caffeine | 2 665 | 803 | 399 | 3 104 | 1 081 | 8 052 |
| cholesterol | 6 536 | 2 236 | 4 650 | 10 519 | 4 217 | 28 157 |
| water32 | 10 609 | 3 439 | 16 014 | 15 242 | 6 745 | 52 050 |
| rwater32 | 10 369 | 3 523 | 15 901 | 17 037 | 6 868 | 53 697 |
| rwater64 (host B) | 110 200 | 35 400 | 764 200 | 166 700 | 71 300 | about 1 147 800 |

Before the non-PT2 optimizations water16 took 16 640 ms and water32 58 477 ms; the CPU
finish step of dh_gpu took 406 s (water16) and about 3 930 s (water32). The HOMO-LUMO
gap of the aligned lattice falls to 3.5 eV at water48 and 2.4 eV at water64; the random
clusters stay at about 8.5 eV.

## Timings (H200 NVL, SCC, job 8925338, ms)

Same settings; water16 median of 3, water32 one run.

| system | dh_gpu | port PT2 part | port pair loop | dh_gpu pair loop | total gradient |
|---|---|---|---|---|---|
| water16 | 98.7 | 185.1 | 60.5 | 61.6 | 2 307.9 |
| water32 | 2 040.3 | 2 258.1 | 1 823.6 | 1 794.0 | 9 530.4 |

Against the V100: total 4.3x (water16) and 5.5x (water32) faster, pair loop 7.4x and
7.6x. The pair loop matches dh_gpu again (0.98x, 1.02x). FP32 makes the pair loop
1.27x (water16) and 1.07x (water32) slower on the H200, whose FP64 tensor cores run
DGEMM about as fast as SGEMM, so `fp_type='FP32'` pays off only on GPUs with a low
FP64 rate (measured on the V100).

## Multi-GPU

The pair loop splits the active occupied orbitals over the GPUs of
`gpu4pyscf.lib.multi_gpu`. On 2x L40S (SCC job 8925853) the split agrees with one GPU
to 2.8e-14 in e_os (of 197) and 5.7e-14 in FP32, Gh bitwise; two runs on one GPU
differ by the same amount (atomicAdd order). `test_multi_gpu_pair_loop` passes there.
No multi-GPU timing was taken.

## Builds

Branch 5 (51496666) on SCC: CUDA 12.8 (`75-real;80-real;90-real`) and CUDA 11.8
(`70;80-real`, the CUDA 11 wheel list) build every library; HIP in the image of the
HIP workflow (`rocm/dev-ubuntu-24.04:7.2.4`, `HIP_ARCHITECTURES=all`) and SYCL with the
SYCL workflow's oneAPI 2026.2.0 (`generic`) build the new `mp` library. All four
`libmp.so` export `dfmp2_amplitudes` and `dfmp2_amplitudes_fp32`. The CUDA 11.8 build
passes the mp tests, `test_dfmp2_grad.py` and the tests of the two changed existing
modules (`test_df_rhf_grad.py`, `test_tdrks_grad.py`) on a V100: 51 passed, the
multi-GPU test skipped (libxc 0.7, the newest CUDA 11 build). The table of checks is
in the review document.

## Not done

- Unrestricted references (UMP2, UKS double hybrids).
- No run on AMD or Intel GPUs: the HIP and SYCL builds were compiled, not executed.
- No multi-GPU timings. The A100 timing jobs (SCC 8912083, 8912084) have been queued
  since 2026-11-24 and had not started when this was written.
