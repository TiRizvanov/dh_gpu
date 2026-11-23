# The computation

This page describes what the programs compute, for readers without a
chemistry background. The inputs are arrays, the outputs are a few numbers,
matrices and a gradient, and a reference answer comes with every test system.
[theory.md](theory.md) has the derivation.

## Context

Double-hybrid density functionals are the most accurate rung of density
functional theory. Their energy has two parts: a hybrid DFT calculation (the
SCF part, which GPU4PySCF already runs on the GPU) and a second-order
perturbation correction (the PT2 part, the same formula as MP2) evaluated
with the SCF orbitals. Geometry optimization and molecular dynamics also
need the gradient of the energy with respect to the atom positions.
GPU4PySCF supports neither ("Double hybrid functionals are not supported" in
its README), and PySCF has no gradient for density-fitted MP2.

The PT2 part is built from three-index integrals over Gaussian functions
(density fitting, also called resolution of the identity, RI). Its energy
costs O(N^5) multiply-adds, almost all of them matrix products; its gradient
adds derivative integrals that are contracted on the fly with a large
three-index array, the same pattern as step 3 of the sgX project. This
repository computes the expensive part of the PT2 energy and gradient on the
GPU. `tools/dh_reference.py` finishes the gradient on the CPU (the cheap
part) and is checked against finite differences.

## Inputs

Everything is in `data/<system>/`, written by `tools/export_system.py`:

- An orbital basis and an auxiliary basis, as shells of Cartesian Gaussians
  (the same format as the sgX project, `src/common.h`): s, p, d shells in the
  orbital basis (`nao` functions), s, p, d, f shells in the auxiliary basis
  (`naux` functions).
- Molecular orbital coefficients `C` (`nao x nmo`, column `p` is orbital `p`)
  and orbital energies `e` (`nmo`). The first `nocc` orbitals are occupied;
  the lowest `nfrozen` of them are left out of the PT2 part (frozen core),
  the other `nact` are active; the remaining `nvir` are virtual.
- Two scaling factors `c_os` and `c_ss` and the atom positions.

## Outputs

| output | size | meaning |
|---|---|---|
| `E_os`, `E_ss` | 2 numbers | PT2 energy components, `E_PT2 = c_os E_os + c_ss E_ss` |
| `P_occ` | `nact x nact` | PT2 density, occupied block |
| `P_vir` | `nvir x nvir` | PT2 density, virtual block |
| `Y_occ`, `Y_vir` | `nmo x nact`, `nmo x nvir` | Lagrangian terms for the orbital response |
| `grad_ns` | `natoms x 3` | gradient terms from the derivative integrals |

## The nine steps

```
1. J[P][Q] = (P|Q); J = L L^T                          two-center integrals; Cholesky (cuSOLVER)
for each auxiliary batch (range of P):
2.   A[mu][nu][p] = (mu nu|P)                          three-center integrals (kernel)
3.   (oa|P) = sum_mu nu C[mu][o] C[nu][a] A            matrix products; after all batches B = L^-1 (oa|P)
4. for each active occupied i:                         the O(N^5) part: 4 matrix products and 1 kernel per i
     V[a][j][b] = sum_Q B[i][a][Q] B[j][b][Q]          (ia|jb)
     t = V / (e_i + e_j - e_a - e_b), Tt = (c_os + c_ss) t - c_ss t^T, E_os, E_ss
     Gh[i] = Tt B;  P_vir += 2 Tt t^T;  P_occ += -2 Tt t^T (other index order)
5. Gamma = L^-T Gh, c = L^-T B, gamma = Gamma^T c       triangular solves, a matrix product
                                                       (dh_gpu: gamma = (Gamma^T B) L^-1)
for each auxiliary batch:
6.   A[mu][nu][p] = (mu nu|P) again                    three-center integrals (kernel)
7.   X += ..., Z += ..., Gamma[mu][nu][p] = C C Gamma   matrix products
8.   grad += 4 sum Gamma[mu][nu][p] d(mu nu|P)          derivative integrals contracted on the fly (kernel)
9. Y = 4 C^T [X Z]; grad += -2 sum gamma d(P|Q)         matrix products, two-center derivative kernel
```

`src/dh_cpu.cpp` is this page written as C++ loops and is the readable
specification; `src/dh_gpu.cu` runs the same steps with cuBLAS, cuSOLVER and
the kernels in `src/int2c.cu`, `src/int3c.cu` and `src/pt2.cu`. Both process
the auxiliary functions in batches so that `A` fits in memory; the results do
not depend on the batch size (`--batch-mb`). `dh_gpu` runs the gradient pass
in reverse batch order and starts with the integrals of the last B-pass batch,
which are still on the GPU, so with one batch it skips step 6 and the
half-transformation `(mu i|P)` of step 7. Step 3 transforms the occupied index
first (`nocc < nvir`), and step 7 forms `X` from `sum_a C[nu][a] Gamma^P_ia`,
the array it needs for `Gamma[mu][nu][p]` anyway.

The three-center integral `(mu nu|P)` is the Coulomb interaction between the
product of two orbital basis functions and one auxiliary function, and its
derivative is taken with respect to the three atom positions. Both are
evaluated with the McMurchie-Davidson scheme of the sgX project
(`src/hermite.h`, `src/integrals.h`): Gaussian product, Hermite coefficients,
Boys function, Hermite Coulomb integrals, assembly. The work is organized by
(orbital shell pair, auxiliary shell) task; the derivative uses
d/dA (l) = 2 alpha (l + 1) - l (l - 1) on the first orbital shell and on the
auxiliary shell, and translational invariance for the third center.

## Sizes

For `water16_def2svp_b2plyp`, the main benchmark (16 water molecules,
def2-SVP and def2-SVP-RI, B2PLYP):

| quantity | value |
|---|---|
| orbital basis functions `nao` | 400 (192 shells, 18,528 shell pairs before screening) |
| auxiliary functions `naux` | 1,360 (448 shells) |
| occupied `nocc` | 80 (16 frozen, 64 active) |
| virtual `nvir` | 320 |
| `A`, one batch with all `P` | 1.74 GB |
| `B` (`nocc x nvir x naux`) | 0.28 GB |
| step 4, matrix products | 2.6 x 10^12 flop |
| steps 3, 5 and 7, matrix products and solves | 0.6 x 10^12 flop |
| (shell pair, auxiliary shell) tasks per integral pass | up to 8.3 x 10^6 |

At the V100's 7 TFLOP/s in double precision the matrix products take about
0.5 s; the integral kernels are what has to be made fast, as in sgX.

## Where the time goes

The CPU reference on an Apple M4 laptop (10 threads, plain loops, not
BLAS), `water16_def2svp_b2plyp`, in ms. Laptop numbers vary with background
load and are for orientation only; `log.txt` uses the V100 nodes.

| step | ms |
|---|---:|
| 1 metric | 99 |
| 2 3c integrals, B pass | 397 |
| 3 transform to B | 5,937 |
| 4 PT2 pair loop | 106,629 |
| 5 back-transform | 8,438 |
| 6 3c integrals, gradient pass | 700 |
| 7 transforms, gradient pass | 11,696 |
| 8 3c derivative contraction | 1,981 |
| 9 Y, 2c derivatives | 27 |
| total | 135,968 |

On the CPU the matrix products dominate. On the GPU they run in cuBLAS at
close to peak, while the integral kernels of v1 are simple (one thread per
task, arrays in local memory), so a much larger share of the GPU time is in
steps 2, 6 and 8. Measured on a V100 (node gpu2, median of 3, one job,
log.txt "summary"):

| step | v1 | final |
|---|---:|---:|
| 1 metric | 2.6 | 1.9 |
| 2 3c integrals, B pass | 23.9 | 16.0 |
| 3 transform to B | 43.5 | 29.3 |
| 4 PT2 pair loop | 544.7 | 449.2 |
| 5 back-transform | 30.8 | 24.0 |
| 6 3c integrals, gradient pass | 23.9 | 0.0 |
| 7 transforms, gradient pass | 47.2 | 24.7 |
| 8 3c derivative contraction | 311.5 | 35.5 |
| 9 Y, 2c derivatives | 7.6 | 1.9 |
| download | 1.6 | 1.5 |
| total | 1037.4 | 584.0 |

The CPU numbers to beat come from `tools/pyscf_baseline.py`: PySCF's DF-MP2
energy (energy only; PySCF has no DF-MP2 gradient) and the NumPy reference
for everything `dh_gpu` computes. During the export of `water16` the NumPy
reference took 95 s on the same laptop (8 threads).

## Correctness

- The reference arrays come from `tools/dh_reference.py` with PySCF's own
  integrals (libcint), an independent code. Its energies match PySCF's
  DF-MP2 to 1e-14 and its complete gradient matches finite differences
  (theory.md).
- Both drivers compare every output with the reference and print the largest
  error of each; the default tolerance is `1e-8` for all of them. The CPU
  reference reaches 1e-14 to 6e-13 on every system, with one batch and with
  many.
- Atomics and a different summation order change the last digits from run
  to run. That is expected; errors near `1e-8` are not.
- Intermediates in the raw auxiliary basis (`Gamma`, `gamma`) are sensitive
  to rounding: the metric `J` of the Cartesian def2-SVP-RI basis has a
  condition number of 1.8e8 for water4. The checked outputs are not.
- If you change `src/hermite.h`, `src/integrals.h` or `src/boys.h`, run
  `make test` (no GPU needed): the CPU reference shares those headers.

## Facts about the GPU code

`log.txt` records every version with its timing, profile and checks. The
code differs from v1, the first build, in these points:

- Steps 1, 3, 4, 5, 7 and 9 are cuBLAS and cuSOLVER calls through row-major
  wrappers (`gemm_rm`, `gemm_rm_batched` in `src/dh_gpu.h`). In step 4 the
  `V` and `Gh` products run at about 6 TFLOP/s, 85 percent of the V100's
  FP64 peak; `P_occ` is one strided batch of `nvir` small products (v2), and
  the amplitude kernel reads through shared-memory tiles (v10).
- Step 3 transforms the occupied index first (v6), step 5 forms `gamma` as
  `(Gamma^T B) L^-1` (v9), and the gradient pass starts with the integrals
  of the last B-pass batch, the only one that is not a remainder (v3, v13).
- Steps 2, 6 and 8 (and the two-center kernels) map one thread to one
  (shell pair, auxiliary shell) task with one launch per class
  (l_i, l_j, l_P): one warp per block, 32, 16 or 8 lanes per shell pair
  (v4), and the class launches run concurrently on eight streams (v7).
  deriv3c gives each auxiliary primitive its own lane (v12), differentiates
  with respect to the auxiliary center by a Hermite shift (v5) and sums the
  bra factors of its three terms per direction once (v8). The integral loops
  are not unrolled, so the per-thread arrays (`R`, `W`, the density block)
  live in local memory; the batch planner keeps that memory free (fix entry).
- On `water16` the pair loop is about 77 percent of the time and runs at the
  speed of its FP64 matrix products; the transforms, the integral kernels and
  the rest take the other 23 percent.
