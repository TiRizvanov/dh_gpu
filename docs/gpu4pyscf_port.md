# Porting the RI-PT2 gradient to GPU4PySCF: design

Status: design only. No code, issue or pull request has been written or posted
upstream. Every GPU4PySCF reference below is pinned to commit
`6cf69ba3bd9f530039e7ca23e38ec062184fad81` (master, 2026-11-22), shortened as
`G/<path>#L<n>` for
`https://github.com/pyscf/gpu4pyscf/blob/6cf69ba3bd9f530039e7ca23e38ec062184fad81/<path>#L<n>`.
PySCF references (`P/...`) are pinned to `6b288fdce1401786eac569a475715d66ad45a4d5`.

## 1. Goal and the main decision

GPU4PySCF has the DF-MP2 energy on the GPU (`G/gpu4pyscf/mp/dfmp2.py#L99`) but
no MP2 gradient (`MP2Base.Gradients` raises `NotImplementedError`,
`G/gpu4pyscf/mp/mp2.py#L372`) and no double hybrids ("Double hybrid functionals
are not supported", `G/README.md#L198`). PySCF has no DF-MP2 gradient either.
The port adds the RI-MP2 / SCS-MP2 / double-hybrid analytic gradient.

Decision: port the algorithm, not dh_gpu's integral code. GPU4PySCF already has
batched Rys three-center integrals for any orbital l up to 4 and auxiliary l up
to 6, spherical and Cartesian, general contractions, and an on-the-fly
contraction of a three-index density with the three-center derivative
integrals. dh_gpu's McMurchie-Davidson kernels cover only Cartesian s, p, d /
s-f and would duplicate that. What GPU4PySCF lacks is the PT2 part: the pair
loop with amplitudes, `Gh`, `P_occ`, `P_vir`, the Lagrangian terms `Y`, the
back-transformation to the raw auxiliary basis, and the assembly of the relaxed
gradient. Those are dense algebra on CuPy arrays plus one small kernel, and
they are what the port adds. `tools/dh_reference.py` is the line-by-line
blueprint; dh_gpu's measured design choices (log.txt) carry over.

## 2. Rules the port must follow

From GPU4PySCF's `CONTRIBUTING.md` and PySCF's
`agent-recipes/` (GPU4PySCF has no `AGENTS.md` of its own and points to
PySCF's):

- Kernels must run on sm_70 with CUDA 11 and 12 ("Please avoid using features
  that are only available on CUDA compute capability 80 or newer",
  `G/CONTRIBUTING.md#L48`). CuPy arrays are the default container; functions
  accept NumPy or CuPy input from PySCF objects. Keep PySCF names and
  signatures where a PySCF counterpart exists; provide `to_gpu`/`to_cpu` where
  sensible.
- Tests compare with PySCF CPU values and check data conversions
  (`G/CONTRIBUTING.md`). New source files carry the Apache-2.0 header.
- Lint: ruff 0.15 with `G/.ruff.toml` (line length 120, single quotes).
- Reuse existing functions only within their stated contract; if a function
  must do more, generalize its contract explicitly, never feed it a disguised
  input (`P/agent-recipes/skills/pyscf-pr-review.template.md`, "Respect
  function contracts when reusing code"). This governs steps 8 and 9 below.
- Small, complete changes; focused regression tests on small systems; do not
  relax tolerances to pass (`P/agent-recipes/agents/AGENTS.md`).
- Neither repository requires an issue before a PR; PySCF's PR template asks to
  "consider opening one first". We open one first (section 8).

## 3. Step by step: reuse or new

dh_gpu step numbers are those of docs/problem.md.

| step | reuse from GPU4PySCF | new in the port |
|---|---|---|
| 1 metric, factorization | `get_j2c_bdiv`, `get_j2c_decomp_gpu` (CD, or eig with a lindep threshold) `G/gpu4pyscf/mp/dfmp2_addons.py#L333`, `#L398` | none |
| 2, 6 three-center integrals | `Int3c2eOpt(mol, auxmol).build()` and `.int3c2e_evaluator(...)`: compressed, batched (mu nu\|P) blocks `G/gpu4pyscf/df/int3c2e_bdiv.py#L118`, `#L153` | batching for the gradient pass; keep the last batch for reuse (dh_gpu v3, v13) |
| 3 B = L^-1 (ia\|P) | `get_j3c_ovl_gpu_bdiv`, `decompose_j3c_gpu` `G/gpu4pyscf/mp/dfmp2_addons.py#L880`, `#L507`; driver `dfmp2_kernel_one_gpu` `G/gpu4pyscf/mp/dfmp2_drivers.py#L45` | keep `B` after the energy; active/frozen split |
| 4 pair loop | energy only: `get_dfmp2_energy_pair_intra` (one GEMM per pair i >= j) `G/gpu4pyscf/mp/dfmp2_addons.py#L1108` | per-i loop with `Tt`, `Gh_i = Tt_i B`, `P_vir`, `P_occ` (section 4) |
| 5 Gamma = L^-T Gh, gamma | algebra pattern of the DF exchange gradient, `_jk_energy_per_atom` `G/gpu4pyscf/df/grad/rhf.py#L63` (L130-152, L253-259); `cupyx.scipy.linalg.solve_triangular` | `Gamma`, and `gamma = (Gamma^T B) L^-1` (dh_gpu v9) |
| 7 X, Z, Gamma^P_mu nu | `cupy_helper.contract`; raw blocks from `int3c2e_evaluator` | `Y_occ`, `Y_vir`; `Gamma^P_mu nu` in the sorted Cartesian pair layout |
| 8 4 sum Gamma^P_mu nu d(mu nu\|P) | CUDA `sum_ejk_int3c2e_ip1` `G/gpu4pyscf/lib/gvhf-rys/ejk_int3c2e_ip1.cu#L764`, driven by `_jk_energy_per_atom` `G/gpu4pyscf/df/grad/rhf.py#L156-245` | a helper with an explicit contract: per-atom derivative of sum Gamma^P_mu nu (mu nu\|P) for a compressed three-index density, factored out of `_jk_energy_per_atom` so both the J/K gradient and the PT2 gradient call it |
| 9 -2 sum gamma_PQ d(P\|Q) | `int2c2e_ip1_per_atom` `G/gpu4pyscf/df/int3c2e_bdiv.py#L683` | none; its normalization (I derive -4x its output for our term from a commented line at `G/gpu4pyscf/df/grad/rhf.py#L262`) must be fixed by a finite-difference test first |
| Z-vector | `scf.cphf.solve` `G/gpu4pyscf/scf/cphf.py#L29`; `gen_response` (`_gen_rhf_response`, inherited by RKS, f_xc and hybrid K included) `G/gpu4pyscf/scf/_response_functions.py#L20` | right-hand side from `Y`, frozen-active block `P_Ii` |
| relaxed P, W, Tr(P F^x) - Tr(W S^x) | the TDDFT gradient is the template: `G/gpu4pyscf/grad/tdrks.py#L35` (unrelaxed densities, `cphf.solve`, energy-weighted density, `contract_h1e_dm`, `get_dh1e`, `jk_energies_per_atom` with density pairs, `_contract_xc_kernel`) | the PT2 densities in that template; GPU `make_h1` returns only occupied columns (`G/gpu4pyscf/hessian/rhf.py#L445`), so it cannot give Tr(P F^x) |
| SCF gradient | `grad/rks.py` and `df/grad/rks.py` with `grid_response` `G/gpu4pyscf/grad/rks.py#L834` | none |

## 4. What stays custom

- The pair loop (step 4): for each active `i`,
  `V_i = B_i B_act^T` (one GEMM), the amplitude step, `Gh_i = Tt_i B_act`,
  `P_vir += 2 Tt_i t_i^T`, and `P_occ` as one strided batch of `nvir` small
  products into per-`a` partial sums reduced at the end. The single product
  over `k = (a, b)` gives an `nact x nact` result and runs at 0.48 TFLOP/s on
  a V100; the batch runs at 2.45 (dh_gpu v2, tools/microbench). `B` is
  addressed per `i`, so the loop works with `B` on the GPU or streamed from
  pinned host memory, like `dfmp2_kernel_multi_gpu_cderi_cpu`
  (`G/gpu4pyscf/mp/dfmp2_drivers.py#L182`).
- The amplitude kernel: `t = V / D`, `Tt = (c_os + c_ss) t - c_ss t^T`, `E_os`,
  `E_ss`, with the transposed tile staged in shared memory (dh_gpu v10, 2x over
  the strided read). A CuPy `RawKernel` of about 40 lines, written with the
  `gpu_compat.h` conventions so the HIP and SYCL builds are not broken.
- Driver code for the relaxed density and gradient assembly (sections 3, 5).

The (i, j) symmetry is deliberately not used: `P_occ` pairs `t_ij` with `t_il`
for every `j` and `l` and would need half of the amplitudes in memory
(docs/optimization_ideas.md, idea 6).

## 5. API

PySCF names where a counterpart exists:

```python
from gpu4pyscf import dft
from gpu4pyscf.mp import dfmp2

# RI-MP2 / SCS-MP2 gradient on an RHF reference
mp = dfmp2.DFMP2(mf, frozen=nfrozen, auxbasis='def2-svp-ri')
mp.kernel()
g = mp.Gradients().kernel()                    # (natm, 3), PT2 energy gradient incl. the SCF part
rdm1 = mp.make_rdm1(relaxed=True)              # as pyscf.mp.dfmp2_native.DFRMP2.make_rdm1

# Double hybrid: the DFT part is an ordinary RKS, the PT2 part is explicit
mf = dft.RKS(mol, xc='0.53*HF + 0.47*B88, 0.73*LYP').density_fit()
dh = dfmp2.DoubleHybrid(mf, c_os=0.27, c_ss=0.27, frozen=nfrozen, auxbasis='def2-svp-ri')
e_tot = dh.kernel()                            # E_SCF + c_os E_os + c_ss E_ss
g = dh.Gradients().kernel()                    # SCF gradient (grid response on) + PT2 gradient
```

- `c_os`, `c_ss` are explicit attributes (MP2 1, 1; SCS-MP2 6/5, 1/3; B2PLYP
  0.27, 0.27). Mapping `xc='B2PLYP'` to the DFT part and the PT2 coefficients is
  a later, separate change: how PySCF/libxc parse that name is not verified
  here, and the coding-style template asks not to invent conventions silently.
- `auxbasis` is the RI basis for the PT2 part, independent of the SCF JK-fit
  basis (`gpu4pyscf.mp.RMP2` currently reuses `mf.with_df.auxbasis`,
  `G/gpu4pyscf/mp/__init__.py#L18`, which is not what a double hybrid wants).
- Intermediates are attributes for tests and for reuse: `e_os`, `e_ss`,
  `p_occ`, `p_vir`, `y_occ`, `y_vir`, `grad_ns`, the same names and layouts as
  dh_gpu's `--save` output, so `tools/dh_reference.py` checks them directly.
- `fp_type='FP32'` follows the existing `DFMP2.fp_type`: FP32 `V` and `Gh`
  products, everything else FP64 (dh_gpu `--mixed`); FP64 is the default.

## 6. Spherical basis, high l, contractions, memory

- Spherical and Cartesian: GPU4PySCF works internally on a sorted,
  segment-contracted Cartesian basis (`SortedMole`) and maps to the user's
  basis with `ctr_coeff` (`G/gpu4pyscf/gto/mole.py#L618`, `#L990`); DF-MP2
  already transforms (ia\|P) to a spherical auxiliary basis
  (`sph2cart_j3c_ovl_bdiv`). The PT2 tensors (`B`, `Gh`, `Gamma`) live in the
  MO x auxiliary basis and need no transformation; only `Gamma^P_mu nu` for
  step 8 goes back to the sorted Cartesian pairs (`apply_C_dot`-type helpers).
  The metric: the DF gradients use Cholesky for a spherical and an eigen
  solve for a Cartesian auxiliary basis (`G/gpu4pyscf/df/grad/rhf.py#L136`);
  the port does the same (dh_gpu's Cartesian def2-SVP-RI metric has condition
  number 1.8e8 on water4).
- High l: orbital l up to 4, auxiliary l up to 6 (`LMAX`, `L_AUX_MAX`,
  `G/gpu4pyscf/df/int3c2e_bdiv.py#L47`), inherited from the reused kernels; the
  custom code has no l dependence. Derivative tests with auxiliary l = 5, 6
  were not found upstream, so the port's tests include one.
- General contractions: handled by `SortedMole` and the pair re-contraction in
  the DF tensor (`_create_pair_recontractor`). dh_gpu passes on cc-pVDZ /
  cc-pVDZ-RI with general contractions (log.txt), the reference for the tests.
- Memory: `B` (nocc x nvir x naux), `Gamma` (nact x nvir x naux) and three
  `nvir x nact x nvir` loop buffers dominate (about 163 KB x N^3 for N waters,
  so about 56 waters on a 32 GB V100, docs/optimization_ideas.md idea 9).
  Beyond that: `B` and `Gamma` in pinned host memory, streamed per `i`, and the
  existing multi-GPU split.

## 7. Test plan

All with small systems in `gpu4pyscf/mp/tests/` and
`gpu4pyscf/df/tests/`, following the existing `KnownValues` style:

1. Intermediates against `tools/dh_reference.py` (PySCF integrals, validated
   against finite differences, docs/theory.md): `e_os`, `e_ss`, `p_occ`,
   `p_vir`, `y_occ`, `y_vir`, `grad_ns` to 1e-8 for water (MP2, SCS-MP2,
   B2PLYP, frozen core), Cartesian and spherical, def2-SVP and cc-pVDZ, one
   molecule with d and f functions; the reference values stored in the test.
2. The new step-8 helper and step 9 on random densities: translational
   invariance (`abs(g.sum(0)).max() < 1e-12`) and central finite differences of
   an energy built from PySCF's `aux_e2` and `int2c2e`, the pattern of
   `test_j_energy_per_atom` in `G/gpu4pyscf/df/tests/test_df_rhf_grad.py`;
   include an auxiliary shell with l = 5.
3. Full gradients against central finite differences of the total energy
   (`mf.as_scanner()`): MP2 and SCS-MP2 on RHF, B2PLYP on RKS with grid
   response, frozen core on and off. dh_gpu's reference reached 4.4e-8 to
   4.6e-8 hartree/bohr with a 5e-4 bohr step (docs/theory.md).
4. Conversions: PySCF CPU objects as input; `to_cpu` where a CPU class exists.
5. `fp_type='FP32'`: the energy to 1e-6 and the gradient to a bound measured
   first (dh_gpu `--mixed` gives the numbers, log.txt).
6. Benchmark-marked test on water16 against the CPU reference timing.

## 8. Plan of pull requests

One issue, then small PRs, each complete and tested:

1. The step-8 helper factored out of `_jk_energy_per_atom` with its own
   contract and tests (no behaviour change for J/K).
2. `DFMP2` keeps `B` and computes the unrelaxed densities and `Y`
   (`make_rdm1(relaxed=False)`), tested against the CPU reference.
3. Relaxed density and `DFMP2.Gradients` (RHF reference).
4. `DoubleHybrid` with an RKS reference and its gradient.
5. `fp_type='FP32'` for the gradient, host-resident `B` for large systems.

## 9. Draft issue

For GPU4PySCF's issue tracker. Not posted.

> **Title:** RI-MP2 / double-hybrid analytic gradients on the GPU
>
> GPU4PySCF has the DF-MP2 energy but no MP2 gradient, and double hybrids are
> listed as not supported. PySCF has no DF-MP2 gradient either. I would like
> to contribute the RI-MP2, SCS-MP2 and double-hybrid (B2PLYP-type) analytic
> gradient, frozen core included.
>
> I have a validated reference: a NumPy/PySCF implementation of the full
> gradient that matches finite differences of the total energy to about 5e-8
> hartree/bohr, and a standalone CUDA prototype of the expensive part (pair
> loop, Lagrangian terms, three- and two-center derivative contractions) that
> reproduces it to 1e-11 or better on water clusters up to 48 molecules on a
> V100; with the cheap terms added on the CPU, the full double-hybrid
> gradient of water16 matches the reference to 1.4e-13 hartree/bohr. On
> water16 (def2-SVP / def2-SVP-RI) the prototype takes 0.58 s for the
> expensive part.
>
> Plan, reusing existing GPU4PySCF code: `Int3c2eOpt` and the DF-MP2 drivers
> for the integrals and `B`; the `sum_ejk_int3c2e_ip1` kernel for the
> three-center derivative terms, through a helper factored out of
> `df/grad/rhf.py::_jk_energy_per_atom` so its contract stays explicit;
> `int2c2e_ip1_per_atom`; `scf.cphf.solve` and `gen_response` for the Z-vector;
> the TDDFT-gradient machinery for the Fock-derivative terms. New code: the PT2
> pair loop with amplitudes and densities, the Lagrangian terms, and the
> gradient assembly. API: `DFMP2.Gradients()`, `make_rdm1(relaxed=True)`, and
> a `DoubleHybrid(mf, c_os, c_ss, auxbasis)` class with explicit coefficients.
>
> Questions before I start:
> 1. Is this in scope, and is the split into small PRs (helper, unrelaxed
>    densities, gradient, double hybrid) the preferred way to submit it?
> 2. Should double hybrids get their own class, or should `xc='B2PLYP'` on RKS
>    select the PT2 part?
> 3. Must new kernels build for HIP and SYCL, or is CUDA enough at first?

## 10. Open points to settle before coding

1. How PySCF/libxc parse `xc='B2PLYP'` (the DFT part and the 0.27 PT2 factor).
2. The normalization of `int2c2e_ip1_per_atom` and `sum_ejk_int3c2e_ip1`
   (finite-difference test, section 7 item 2).
3. Whether new kernels must compile for HIP and SYCL (CI builds them,
   `hip_build.yml`, `sycl-cpu-ci.yml`; no written rule found).
4. Maintainers' view on an issue before the PR (not stated in GPU4PySCF's
   documents).
