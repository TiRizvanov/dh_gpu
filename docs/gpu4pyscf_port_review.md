# GPU4PySCF port: per-branch self-review

Local branches of a GPU4PySCF clone, developed on `base-6cf69ba` (GPU4PySCF
6cf69ba3), rebased on upstream master 1d216e2c and then on c9eea22a (2026-11-24,
without conflicts; the earlier heads are tagged `pt2-grad-N-*-on-6cf69ba` and
`pt2-grad-N-*-on-1d216e2c`). Heads: `pt2-grad-1` cfbb7fe7, `-2` f7187c3d, `-3` 979b933e,
`-4` 7bf0f216, `-5` 83e7843a; the cleanup of 2026-11-26 after this review moved them to
`-2` b6576631, `-3` 6ac05482, `-4` a3b800bc, `-5` a20a0ba7 (`log_gpu4pyscf.txt`, last
entry). Each section is a draft PR
description in the format of PySCF's `.github/PULL_REQUEST_TEMPLATE.md`, followed by
the review against `agent-recipes/skills/pyscf-pr-review.template.md` (PySCF) and
`agent-recipes/skills/gpu4pyscf-coding-style.template.md` (GPU4PySCF).

Common evidence: `log_gpu4pyscf.txt` (every number below), `tools/validate_gpu4pyscf.py`
(test matrix), `tools/bench_gpu4pyscf.py` (timings).

Related issues found on GitHub (read-only search, 2026-11-24): none on MP2 or
double-hybrid gradients; #620 (open, GPU memory use of DF-MP2) relates to branch 5;
#1061 (merged after the base) changes the j2c Cholesky failure check that branch 2
reuses; #1002 (open) touches DF-UMP2 only.

## Branch 1: `pt2-grad-1-int3c2e-ip1`

**Summary.** Factor the `sum_ejk_int3c2e_ip1` driver out of
`df/grad/rhf.py::_jk_energy_per_atom` into `_int3c2e_ip1_per_atom`, the per-atom
derivative of sum D^P_{mu nu} (mu nu|P) for a symmetric three-index density given
in blocks of auxiliary functions. `_jk_energy_per_atom` calls it; results unchanged.

**Motivation.** The DF-MP2 gradient needs the same contraction with a density that
is not built from J/K density matrices (step 8 of the RI-MP2 gradient).

**How tested.** `df/tests/test_df_rhf_grad.py`: new `test_int3c2e_ip1_per_atom`
(finite differences of PySCF `aux_e2` for the AO-pair and the auxiliary parts,
spherical and Cartesian, f/g AOs, an h auxiliary shell; translational invariance;
batch independence) and `test_int2c2e_ip1_per_atom` (fixes the 1/2 normalization
the gradient relies on); the existing J/K fingerprints hold; the CI selection on
df, mp, grad and tdscf: no test changed status against master (junit diff).

**Review.**
- Reuse and contracts: no new kernel; the helper's docstring states the layout
  (pair addresses, evaluator auxiliary order) and the factor 2 that the kernel
  leaves out. The non-Hermitian J/K path halves its D + D^T result, an exact factor.
- Implementation: no behavior change; the removed commented-out assert is replaced
  by the docstring's layout statement.
- Optional: `df/grad/uhf.py` has a near copy of the same driver and could call the
  helper too; left out to keep the change to what the PT2 code needs.

## Branch 2: `pt2-grad-2-rdm1`

**Summary.** `DFMP2.make_rdm1(relaxed=False)` and `mp/dfmp2_rdm.py`: the pair loop
with amplitudes, the unrelaxed density blocks, Gamma and the orbital derivatives Y
(the right-hand side of the relaxed density). `DFMP2.c_os`, `c_ss` (default 1, 1)
scale the energy components, as `ps`, `pt` of `pyscf.mp.dfmp2_native`. New CUDA
library `lib/mp` with the amplitude kernel.

**How tested.** `mp/tests/test_dfmp2_rdm.py`: density against `pyscf.mp.dfmp2_native`
(MP2, SCS-MP2, frozen on/off, spherical and Cartesian); Y against finite differences
of the energy under orbital rotations at fixed orbital energies (independent of any
reference code); Cholesky vs eig metric; f, g, h functions. The test matrix compares
every intermediate with `tools/dh_reference.py` (largest deviation 8.9e-12).

**Review.**
- GPU code style (gpu4pyscf template): `gpu_compat.h` macros, `DECLARE_SHARED`,
  `LAUNCH_KERNEL`, shared-memory block reduction (no 32-lane warp assumption),
  `gpu4pyscf_configure_gpu_target` for the new target. Compiled for all four
  backends (see "Builds and CI replica" below); run on NVIDIA GPUs only, since no AMD
  or Intel GPU was available.
- API: `e_corr` now equals `c_os e_corr_os + c_ss e_corr_ss`; with the defaults
  this is the previous value, so no behavior change for existing users.
- Frozen virtual orbitals raise `NotImplementedError` with a clear message.
- Test file: new `test_dfmp2_rdm.py` beside `test_dfmp2.py`; kept separate because
  its setup (def2-SVP, CPU references) differs from the energy tests' def2-TZVPP
  setup. A reviewer may prefer one file.

## Branch 3: `pt2-grad-3-rhf-gradients`

**Summary.** Relaxed density (`make_rdm1(relaxed=True)`) and `DFMP2.Gradients()`
(new `grad/dfmp2.py`) for an RHF reference, direct or density fitted.

**How tested.** `grad/tests/test_dfmp2_grad.py`: central finite differences of
`e_tot` (MP2; SCS-MP2 with frozen core; a DF reference) and translational
invariance; relaxed density against `dfmp2_native`; the DF exchange routine against
the TDDFT density-pair route, spherical and Cartesian, also with blocks of one
occupied orbital. The Cartesian SCS-MP2 finite differences are
`test_grad_scs_frozen_cart_high_cost`, outside the per-PR selection
(`-k 'not _high_cost'`) and run by the nightly build; the Cartesian AO path stays in
the per-PR run through `test_df_jk_pair` and the intermediates of
`test_dfmp2_rdm.py`. Test matrix: gradient
within 4.1e-8 of `tools/dh_reference.py` (whose CPHF stops near 7e-8 from the exact
Z-vector, log), sums 1e-13.

**Review.**
- References: Weigend and Haser 1997 cited in the module docstring (DOI checked).
- Reuse: `scf.cphf.solve`, `gen_response`, `_hcore_energy`, the TDDFT density-pair
  contractions (direct references, range-separated exchange), `int2c2e_ip1_per_atom`,
  the branch-1 helper. `_df_jk_pair_per_atom` is a separate DF-exchange route with
  a docstring explaining why (the pair route factorizes P, whose rank is nao on real
  relaxed densities): 1.7x on water16 and 2.3x on water32 for this term, and it keeps
  water64 within a 32 GB GPU (A is formed in blocks of occupied orbitals; the pair
  route needs two naux x nao x nocc arrays).
- Scanner: `as_scanner` raises; the inherited SCF scanner would not rerun the PT2 part.
- Example: `examples/post_HF/23-dfmp2_gradients.py`.
- Performance: per-step timings in the log; the non-PT2 steps were optimized
  (factorized Z-vector densities, one pair contraction, the DF exchange route).

## Branch 4: `pt2-grad-4-double-hybrid`

**Summary.** `DoubleHybrid(mf, c_os, c_ss)` on an RKS reference and its gradient:
hybrid and range-separated exchange factors, the XC terms of Tr(P F^A) through
`tdrks._contract_xc_kernel`, grid response of the reference gradient.

**How tested.** Finite differences and translational invariance. Per PR:
`test_grad_double_hybrid` (B2PLYP, frozen core, all four independent coordinates)
and `test_grad_double_hybrid_rsh` (CAM-B3LYP, the two coordinates of H1). Nightly
(`test_grad_double_hybrid_high_cost`): a DSD-type functional (PBE correlation,
c_os != c_ss, no frozen core) and CAM-B3LYP on all coordinates. The test matrix adds
the DSD-PBEP86-like functional with P86 correlation against `tools/dh_reference.py`.

**Review.**
- Contract of `_contract_xc_kernel`: called with P/2 because it builds the f_xc term
  from 2 rho[dmvo]; the comment states this. The one-line `getattr` in tdrks.py lets
  a non-TDDFT gradient object call it.
- Known limits, stated in errors and docstrings: no NLC, no meta-GGA; the PT2 XC
  terms carry no grid response (translational invariance 1e-8 to 6e-8 at grid level
  3 for DFT references, as GPU4PySCF's TDDFT gradients).
- `xc='B2PLYP'` is not parsed by PySCF's libxc; the example gives the functional
  explicitly. The P86 correlation SCF gradient misses finite differences by about
  1e-5 independent of this work (log); a reviewer may want an issue for it.
- Example: `examples/post_HF/24-double_hybrid_gradients.py`.

## Branch 5: `pt2-grad-5-fp32-host-b`

**Summary.** `fp_type='FP32'` for the two large pair-loop products; B, Gh and Gamma
in pinned host memory (`force_outcore`, or automatically when they do not fit); the
pair loop split over the GPUs of `gpu4pyscf.lib.multi_gpu` (contiguous ranges of
active occupied orbitals, B broadcast or streamed from host memory by each GPU, the
energies and the P blocks reduced on device 0).

**How tested.** FP32 against FP64 (energy, gradient); the host pair loop in four
blocks against the GPU loop; `force_outcore` against in-core intermediates;
`test_multi_gpu_pair_loop` (the split loop against one GPU for all occupied
orbitals, FP64 and FP32, 1e-12; skipped with one GPU). On 2x L40S the split loop
agrees with one GPU to 2.8e-14 in e_os (of 197) and bitwise in Gh; the same size of
difference appears between two runs on one GPU (the order of the kernel's atomicAdds).

**Review.**
- FP32 check of the host loop: its energies and P are compared at 1e-6, the bound
  the test already used for Gh. cuBLAS may choose another SGEMM for the shorter
  blocks of j, which moved e_os by 5.3e-8 on an L40S (sm_89) and 9.5e-8 on an H200
  (sm_90), and by nothing on the V100; the FP64 pass keeps 1e-12.
- FP32 pays off only on GPUs with a low FP64 rate: pair loop 1.55x to 1.73x faster
  on the V100, 1.07x to 1.27x slower on the H200 (FP64 tensor cores). The default
  stays FP64; the docstring could say this.
- Multi-GPU: only the pair loop (the O(N^5) step) is split; the steps after it run
  on device 0. `multi_gpu.array_reduce` emits a warning in its p2p branch
  (`lib/multi_gpu.py:173`) on 2x L40S; it is upstream code and the result is correct.
- `force_outcore` was a placeholder attribute; it now has a meaning for
  `make_rdm1` and the gradients, documented in the class docstring.

## Builds and CI replica (whole stack, branch 5 at 51496666)

Checks that run automatically on a PR to master: `lint.yml`, both jobs of
`unittest.yml` (single GPU on a V100, multi-GPU on 2x T4), `hip_build.yml` (PRs
touching `gpu4pyscf/lib/**`, as this one does) and `sycl-jlse-ci.yml` (SYCL build and
tests on an Intel GPU at JLSE; for PRs from forks a scheduled poller starts it).
`sycl-cpu-ci.yml` runs only when started by hand, and `pypi_wheel.yml` (with the
CUDA 11.8 wheels) only at release. Reproduced here:

| check (workflow, trigger) | here | result |
|---|---|---|
| lint (`lint.yml`, PR) | ruff 0.15, `.ruff.toml` and the NPY selection, every head, on the Mac | no findings |
| unit tests, single GPU (`unittest.yml`, PR) | V100 node, PySCF 2.14, libxc 0.9.0, CI markers, `-n 4`; df, mp, grad and tdscf only (CI runs the whole package) | 523 passed; master's one failure (PCM, no solvent library), one more skip (multi-GPU) |
| unit tests, multi-GPU job's pins (`unittest.yml`, PR) | V100 node, PySCF 2.8, scipy 1.17, libxc 0.8.1, one V100, same four directories | 519 passed; same as master plus 16 new |
| multi-GPU test (`unittest.yml` multi-GPU job, PR) | SCC 2x L40S, mp tests and `test_dfmp2_grad.py` | passes; 2x RTX 6000 (sm_75, as the CI's T4s): queued |
| HIP (`hip_build.yml`, PR) | SCC, `rocm/dev-ubuntu-24.04:7.2.4` under Singularity, `HIP_ARCHITECTURES=all`, target mp | builds |
| SYCL on an Intel GPU (`sycl-jlse-ci.yml`, PR) | not reproduced (no Intel GPU); closest: build with the toolchain of `sycl-cpu-ci.yml` (manual), oneAPI 2026.2.0, `generic`, target mp, SCC | builds |
| CUDA 11.8 build (`pypi_wheel.yml`, release) | SCC, CUDA 11.8, gcc 11.2, `70;80-real`, all libraries; tests on a V100 | builds; mp tests, `test_dfmp2_grad.py`, `test_df_rhf_grad.py`, `test_tdrks_grad.py`: 51 passed, 1 skipped |
| CUDA 12.8 build (not a workflow) | SCC, gcc 13.2, `75-real;80-real;90-real` | builds; its sm_75 test is the queued 2x RTX 6000 job |
| CUDA 12.8, same code before the test fix (not a workflow) | SCC, `80;90`, pre-c9eea22a base, H200, 1x and 2x L40S | all pass except the old FP32 bound of `test_host_pair_loop`; with the new bound the L40S passes, the H200's 9.5e-8 is under it (not rerun) |

Notes for the review:
- The HIP and SYCL checks built the `mp` target (with its `gsycl` dependency for
  SYCL), not every library as the workflows do; the other libraries are unchanged
  by this work. Nothing ran on AMD or Intel hardware.
- SCC's own `intel/2024.0` (icpx 2024.0.2) cannot build upstream master's SYCL
  backend: it rejects `-fno-system-debug` from `lib/CMakeLists.txt`. This is a
  toolchain-version issue, not part of this work.
- CUDA 11: `gpu4pyscf-libxc-cuda11x` exists only up to 0.7, so the DFT tests ran
  with an older libxc than the CUDA 12 runs. They pass.
- SCC's GPUs are in `Exclusive_Process` mode. Upstream's `conftest.py` imports
  gpu4pyscf, which creates a cuSOLVER handle in the xdist controller, so `-n 4`
  cannot start workers there; the SCC runs therefore went sequentially. This does
  not affect GitHub CI.
