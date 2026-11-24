# GPU4PySCF port of the RI-MP2 / double-hybrid gradient: report

Local clone of GPU4PySCF, five stacked branches rebased on upstream
master 1d216e2c (pre-rebase versions tagged `*-on-6cf69ba`). Nothing was pushed or
posted. Every number below is in `log_gpu4pyscf.txt` with its job id; the per-branch
review against PySCF's PR-review template is `docs/gpu4pyscf_port_review.md`.

## Branches

| branch | adds | tests (new) |
|---|---|---|
| `pt2-grad-1-int3c2e-ip1` | `_int3c2e_ip1_per_atom`: the `sum_ejk_int3c2e_ip1` driver of `_jk_energy_per_atom` with a stated contract (step 8); J/K results unchanged | FD of `aux_e2` (AO and aux parts, sph/cart, f/g AOs, h aux shell), invariance, batches; `int2c2e_ip1_per_atom` normalization |
| `pt2-grad-2-rdm1` | `DFMP2.c_os/c_ss`, `make_rdm1(relaxed=False)`, `mp/dfmp2_rdm.py` (pair loop, Gamma, Y), `lib/mp` amplitude kernel (gpu_compat.h) | density vs `dfmp2_native`; Y vs FD of orbital rotations; eig metric; f, g, h functions |
| `pt2-grad-3-rhf-gradients` | relaxed density (Z-vector), `DFMP2.Gradients()` (`grad/dfmp2.py`) for direct and DF RHF references, DF exchange route at the rank of D0, example | FD + invariance (MP2, SCS-MP2 frozen core sph/cart, DF reference); relaxed density vs `dfmp2_native`; DF route vs pair route (incl. low memory) |
| `pt2-grad-4-double-hybrid` | `DoubleHybrid(mf, c_os, c_ss)` on RKS: hybrid / range-separated exchange, XC terms, grid response of the reference; example | FD + invariance for B2PLYP, a DSD-type (c_os != c_ss) and CAM-B3LYP references |
| `pt2-grad-5-fp32-host-b` | `fp_type='FP32'` for the two O(N^5) products; B, Gh, Gamma in pinned host memory (`force_outcore`, automatic when needed) | FP32 vs FP64; host loop in blocks vs GPU loop; outcore vs in-core |

Suites (the CI selection on df, mp, grad, tdscf), every branch on base and on master:
only the PCM test fails, as on base and master (no solvent library without Fortran);
no existing test changes status (junit diff).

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
1.73x (water32); gradient changes 1.8e-9, 1.5e-8.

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

## Not done

- Unrestricted references (UMP2, UKS double hybrids).
- HIP and SYCL builds of the new kernel were not compiled (no toolchain); it uses only
  the gpu_compat.h constructs of the existing portable kernels.
