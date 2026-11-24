# GPU4PySCF port: per-branch self-review

Local branches of a GPU4PySCF clone, developed on `base-6cf69ba` (GPU4PySCF
6cf69ba3; those versions are tagged `pt2-grad-N-*-on-6cf69ba`) and rebased on
upstream master 1d216e2c (2026-11-24) without conflicts in the five PRs except one
in branch 5's `sort_gamma` (resolved). Each section is a draft PR description in
the format of PySCF's `.github/PULL_REQUEST_TEMPLATE.md`, followed by the review
against `agent-recipes/skills/pyscf-pr-review.template.md` (PySCF) and
`agent-recipes/skills/gpu4pyscf-coding-style.template.md` (GPU4PySCF, on master
since #1068).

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
the gradient relies on); the existing J/K fingerprints hold; df/mp/grad/tdscf
suites: no test changed status against base (junit diff).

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
  `gpu4pyscf_configure_gpu_target` for the new target. Not built or run for HIP or
  SYCL here (no such hardware or toolchain); the kernel uses only constructs that
  the existing portable kernels use.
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
`e_tot` (MP2; SCS-MP2 with frozen core, spherical and Cartesian; a DF reference)
and translational invariance; relaxed density against `dfmp2_native`; the DF
exchange routine against the TDDFT density-pair route. Test matrix: gradient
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

**How tested.** Finite differences and translational invariance for B2PLYP (frozen
core), a DSD-type functional (PBE correlation, c_os != c_ss) and CAM-B3LYP
(range-separated path); the test matrix adds the DSD-PBEP86-like functional with
P86 correlation against `tools/dh_reference.py`.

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
in pinned host memory (`force_outcore`, or automatically when they do not fit).

**How tested.** FP32 against FP64 (energy, gradient); the host pair loop in four
blocks against the GPU loop; `force_outcore` against in-core intermediates.

**Review.**
- Multi-GPU: not implemented in this branch (see the report: no multi-GPU node was
  reachable for testing).
- `force_outcore` was a placeholder attribute; it now has a meaning for
  `make_rdm1` and the gradients, documented in the class docstring.
