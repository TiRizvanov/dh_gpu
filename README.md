# Double-hybrid PT2 energy and gradient on the GPU

A CUDA implementation of the expensive part of the RI-PT2 energy and
analytic gradient of double-hybrid density functionals (and of RI-MP2 and
SCS-MP2), the piece GPU4PySCF does not have. It is a standalone C++/CUDA
program for a V100 cluster, with the structure and conventions of
the sgX project. Read [docs/problem.md](docs/problem.md) first: it states
the computation as a programming problem, with sizes and timings.
[docs/theory.md](docs/theory.md) derives the formulas, and
[docs/optimization_ideas.md](docs/optimization_ideas.md) lists what to
optimize and why.

Status:

- `tools/dh_reference.py` (NumPy and PySCF) computes the complete analytic
  gradient. It matches PySCF's DF-MP2 energies to 1e-14 and finite
  differences of the total energy to 5e-8 hartree/bohr, for MP2, SCS-MP2 and
  B2PLYP, with and without frozen core (docs/theory.md, "Validation").
- `dh_cpu`, the C++ CPU reference of the GPU steps, passes on every test
  system with errors between 1e-14 and 6e-13, with one auxiliary batch and
  with many.
- `dh_gpu` builds with nvcc 12.9 for sm_70 and passes on every test system
  with errors between 1e-14 and 2e-12, with one auxiliary batch and with
  many; compute-sanitizer memcheck, initcheck and racecheck are clean. On
  `water16` it takes 584 ms on a V100, against 1037 ms for v1 on the
  same node and 49 s for `dh_cpu` with 80 threads; `log.txt` records every
  version, and docs/problem.md has the step times.

## Quick start

On a Slurm GPU cluster (compile on the head node, run on a GPU node):

```
make                                         # dh_gpu for sm_70; the ptxas report goes to make.out
make dh_gpu_debug                            # for compute-sanitizer and cuda-gdb
sbatch scripts/check_gpu.sbatch              # correctness: one and many batches, compute-sanitizer
srun --gres=gpu:1 ./dh_gpu data/water4_def2svp_b2plyp
sbatch scripts/run_gpu.sbatch                # every system, results in dh_gpu_<job>.out
```

Anywhere with a C++ compiler and OpenMP (no GPU needed):

```
make test                                    # CPU reference on the small systems, one and many batches
make test-regressions                        # driver and batch-script checks
./dh_cpu data/water8_def2svp_b2plyp          # 4.6 s on an Apple M4 laptop, 10 threads
```

On macOS install the OpenMP runtime first: `brew install libomp`.

Output of the CPU reference on `water8_def2svp_b2plyp` (laptop, 10 threads):

```
time in ms, run with the median total of 1 run
  1  metric (P|Q), Cholesky              29.164
  2  3c integrals, B pass               103.032
  3  transform to B                     366.306
  4  PT2 pair loop                     2798.130
  5  back-transform, gamma              415.334
  6  3c integrals, gradient pass         55.294
  7  transforms, gradient pass          494.008
  8  3c derivative contraction          320.224
  9  Y, 2c derivatives                    6.739
     download                             0.000
  total                                4590.771
check against the reference (tools/dh_reference.py, PySCF integrals)
  E_os                         -1.467590987103 Ha   (reference -1.467590987103, diff 2.2e-13)
  E_ss                         -0.496444447897 Ha   (reference -0.496444447897, diff -1.3e-14)
  max |P_occ - ref|            1.071e-14
  max |P_vir - ref|            7.618e-15
  max |Y_occ - ref|            6.071e-14
  max |Y_vir - ref|            4.336e-14
  max |grad_ns - ref|          3.305e-14   (tolerance 1.0e-08 for every line)
  E_PT2 = c_os E_os + c_ss E_ss  -0.5302895674 Ha (reference -0.5302895675)
  E_total = E_SCF + E_PT2      -610.3160516161 Ha
PASS
RESULT water8_def2svp_b2plyp total_ms=4590.771 pair_loop_ms=2798.130 int3c_ms=158.326 deriv3c_ms=320.224 max_err=2.21e-13 PASS
```

Both drivers take `--repeat N` (timed builds; the run with the median total
is printed; default 3 for `dh_gpu`, 1 for `dh_cpu`), `--tol X` (tolerance on
every checked output, default `1e-8`), `--batch-mb M` (auxiliary batch size
in MB of three-index integrals; by default `dh_gpu` uses what fits in the
free device memory and `dh_cpu` 512 MB) and `--save DIR` (write the results
for `tools/finish_gradient.py`). Every build is checked outside the timed
region; the drivers stop at the first FAIL and return a non-zero exit code.
`dh_gpu --mixed` (opt-in) forms the `V` and `Gh` products of the pair loop in
FP32 and everything else in FP64; it misses the `1e-8` check by design, so run
it with an explicit `--tol` (on water16 the outputs move by up to 6e-7, the
complete gradient by 3e-9 hartree/bohr, 7e-9 on water32; log.txt "decision B"). FP64 is the
default and unchanged.

## Layout

```
src/common.h              Shell, ShellPair, PrimPair, HOST_DEVICE, LMAX = 2, LMAX_AUX = 3
src/boys.h                Boys function (from sgX)
src/hermite.h             Hermite E coefficients and Hermite Coulomb integrals R
src/integrals.h           3- and 2-center integrals and derivative contractions, one template per class
src/system.h, .cpp        reads data/<system>/; orbital pair data; auxiliary batches
src/harness.h, .cpp       options, timing table, checks, RESULT line, --save
src/linalg_cpu.h, .cpp    CPU matrix products, Cholesky, triangular solves
src/dispatch_cpu.h        run-time class -> template instance (CPU)
src/dh_cpu.cpp            dh_cpu: CPU reference, the nine steps with OpenMP
src/dh_gpu.h              CUDA_CHECK and friends, DeviceData, row-major cuBLAS wrappers, block_sum
src/dh_gpu.cu             dh_gpu: memory, cuBLAS and cuSOLVER steps, timing, driver
src/int3c.cu              three-center kernels: integrals (steps 2, 6), derivative contraction (step 8)
src/int2c.cu              two-center kernels: metric (step 1), derivatives (step 9)
src/pt2.cu                amplitude kernel (step 4), axis swap
tools/                    PySCF scripts: export, reference implementation, gradient check, baselines
tools/microbench/         cuBLAS micro-benchmarks cited in log.txt
scripts/                  Slurm jobs: run every system, correctness checks, profile one system,
                          CPU baselines, same-node comparison of two builds (build_at.sh)
tests/                    driver, saved-result and batch-script regression tests
data/                     exported test systems
docs/                     problem, theory, optimization ideas
log.txt                   optimization log, one entry per version
```

The headers `boys.h`, `hermite.h` and `integrals.h` compile for both the
CPU and the GPU, so the CPU reference and the GPU kernels share one copy of
the integral code; `make test` checks it without a GPU.

Naming: a host variable that holds device memory starts
with `d_` (`gpu.d_B`), and the host copy of a device result starts with `h_`
(`h_energy`). Kernel parameters have no prefix. All arrays are row-major;
`gemm_rm` and `gemm_rm_batched` in `src/dh_gpu.h` turn row-major products
into column-major cuBLAS calls.

## Test systems

| system | nao | naux | occupied (frozen) | virtual | role |
|---|---:|---:|---:|---:|---|
| water1_def2svp_mp2 | 25 | 85 | 5 (1) | 20 | Hartree-Fock reference, quickest check |
| water1_def2svp_b2plyp | 25 | 85 | 5 (1) | 20 | DFT reference |
| water4_def2svp_b2plyp | 100 | 340 | 20 (4) | 80 | profiling |
| water8_def2svp_b2plyp | 200 | 680 | 40 (8) | 160 | profiling, scaling |
| water16_def2svp_b2plyp | 400 | 1,360 | 80 (16) | 320 | main benchmark |
| caffeine_def2svp_b2plyp | 260 | 920 | 51 (14) | 209 | not water: C, N, O, H (tools/molecules/caffeine.xyz) |
| water8_ccpvdz_b2plyp | 200 | 768 | 40 (8) | 160 | cc-pVDZ / cc-pVDZ-RI, general contractions |
| water24_def2svp_b2plyp | 600 | 2,040 | 120 (24) | 480 | scaling |
| water32_def2svp_b2plyp | 800 | 2,720 | 160 (32) | 640 | scaling, several auxiliary batches |
| water48_def2svp_b2plyp | 1,200 | 4,080 | 240 (48) | 960 | scaling, 7 auxiliary batches on a 32 GB V100 |

The first seven are in the repository and were exported with `--full`, so
they also carry the complete gradient. The scaling systems from water24 up are
not in the repository (13 MB for water32); export them into `data/` with
`tools/export_system.py` (without `--full`: the reference intermediates only,
enough for `dh_gpu` and `dh_cpu`; water32 takes 20 minutes on a node
with 40 threads, water48 72 minutes with 80). Files in `data/<system>/`, written by `tools/export_system.py`:

```
system.txt       sizes, method, energies, atoms ("key value" lines)
basis.txt        orbital basis: "shell l nprim offset atom x y z", then "exponent coefficient" lines
auxbasis.txt     auxiliary basis, same format
mo_coeff.bin     nao x nmo MO coefficients
mo_energy.bin    nmo orbital energies
ref_*.bin        reference results: p_occ, p_vir, y_occ, y_vir, grad_ns
ref_grad_pt2.bin, ref_grad_total.bin   complete PT2 and double-hybrid gradients (--full)
```

`.bin` files are raw little-endian doubles, row-major. Coefficients include
all normalization factors. The C++ code sorts the auxiliary shells by
angular momentum and renumbers their functions; no output depends on that
order.

### More systems

```
python3 -m venv .venv
.venv/bin/pip install pyscf==2.14.0
.venv/bin/python tools/export_system.py water24_def2svp_b2plyp water32_def2svp_b2plyp
```

Names are `water<N>_<basis>_<method>`, basis `def2svp` or `ccpvdz`, method
`mp2`, `scsmp2` or `b2plyp` (`tools/systems.py`). The data here was written
with PySCF 2.14.0. Exporting `water16` took 5 minutes on the laptop without
`--full` and 23 minutes with it (the complete gradient is the slow part).
If Python reports that it cannot find the modules in `tools/`, run the
scripts with `PYTHONPATH=tools`.

## The complete gradient

`dh_gpu` computes the expensive part; `tools/finish_gradient.py` adds the
cheap remainder with PySCF on the CPU (Z-vector, relaxed densities, the
one-electron and SCF-like terms) and compares with `ref_grad_total.bin`:

```
./dh_gpu data/water4_def2svp_b2plyp --save out/water4
.venv/bin/python tools/finish_gradient.py water4_def2svp_b2plyp out/water4
```

`tools/check_gradient.py <small system>` repeats the finite-difference
validation of the reference.

## CPU baselines

- `OMP_NUM_THREADS=<n> ./dh_cpu data/<system>`: our C++ reference, plain
  loops. `make dh_cpu_blas` builds the same program with BLAS and LAPACK for
  the matrix products, solves and Cholesky factorization (see the Makefile for
  MKL; with MKL set `MKL_THREADING_LAYER=GNU`). Report numbers from a GPU node (`srun --gres=gpu:1
  --cpus-per-task=<n> ...`), as in the sgX project.
- `.venv/bin/python tools/pyscf_baseline.py <system>`: PySCF's DF-MP2 energy
  (PySCF has no DF-MP2 gradient) and the NumPy reference of everything
  `dh_gpu` computes, both with multithreaded BLAS. PySCF's macOS build runs
  on one thread, so use a Linux node.

## Workflow

The optimization log works as in the sgX project:

1. Branch from `main` for each optimization.
2. Keep every system at PASS: `make test` locally, `scripts/check_gpu.sbatch`
   and `scripts/run_gpu.sbatch` on the cluster.
3. Commit the code. Then measure it and add an entry to `log.txt` in a
   separate commit, so the entry's commit id builds exactly the measured
   version.
4. Merge into `main` through a pull request with one approving review.

A `log.txt` entry:

```
commit <id that builds this version>
<what changed and why, one or two sentences>
references: <guide section, paper>
RESULT water8_def2svp_b2plyp ...       (the RESULT lines printed by dh_gpu)
RESULT water16_def2svp_b2plyp ...
<what the numbers and the profile show, and whether the change is kept>
```

Rules for numbers that go into the log:

- Time the optimized build (`make`). `dh_gpu_debug` is for cuda-gdb and
  compute-sanitizer only.
- Use the median of 3 runs (the default) on a V100 node of the
  cluster, and compare variants in the same job on the same node: the nodes
  differ (the pair-loop products are about 7 percent faster on gpu2 than on
  gpu1), and a build varies by up to 1 percent between jobs.
  `scripts/build_at.sh <commit>` builds a committed version into
  `bench/<commit>/`, and
  `sbatch --nodelist=gpu2 scripts/compare_gpu.sbatch bench/<old>/dh_gpu bench/<new>/dh_gpu`
  times two of them alternately; `scripts/versions_table.sbatch` times a list
  of versions and the CPU baselines (`scripts/run_cpu.sbatch` alone runs the
  CPU baselines) on one node.
- Profile with `sbatch scripts/profile_gpu.sbatch data/water4_def2svp_b2plyp <tag> [kernel regex] [launch count]`;
  reports go to `reports/`, named by tag so they are never overwritten.
- The cluster accepts one job per user in the v100 partition and one in
  long and multinode together; put a check and a comparison in one job.

## Who starts where

| track | start from |
|---|---|
| integral kernels (ideas 2, 3, 5) | `src/integrals.h`, `src/hermite.h`, `src/int3c.cu` |
| screening (idea 4) | `src/int3c.cu`, `src/system.cpp` |
| pipeline: memory, batches, pair loop, streams (ideas 1, 6 to 9) | `src/dh_gpu.cu`, `src/pt2.cu` |
| chemistry, reference data, gradient validation | `tools/`, `docs/theory.md` |

## GPU4PySCF port

The method is ported to GPU4PySCF as five stacked branches on upstream
master c9eea22a, in
[gpu4pyscf-dh-gradients](https://github.com/TiRizvanov/gpu4pyscf-dh-gradients):
DF-MP2 and SCS-MP2 analytic gradients on RHF references, double-hybrid
gradients on RKS references, and an FP32, host-memory and multi-GPU pair
loop. It is not yet submitted upstream.
[docs/gpu4pyscf_port_report.md](docs/gpu4pyscf_port_report.md) has the
validation and the V100 and H200 timings,
[docs/gpu4pyscf_port.md](docs/gpu4pyscf_port.md) the design,
[docs/gpu4pyscf_port_review.md](docs/gpu4pyscf_port_review.md) a review of
each branch, and `log_gpu4pyscf.txt` every run.
