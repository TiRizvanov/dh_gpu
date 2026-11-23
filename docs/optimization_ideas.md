# Optimization ideas

Each idea below is a change to the v1 GPU code with the reason it should
help and how to check it. Read [problem.md](problem.md) first. The status
line under each idea says what log.txt records about it; log every step
(README, "Workflow").

## Rules for every change

- Do not change the basis, the auxiliary basis, the orbitals or the
  scaling factors. They define the answer in the reference files.
- Every system must still print PASS with the default tolerance (`1e-8` on
  every output), with one auxiliary batch and with many
  (`scripts/check_gpu.sbatch`). Put the largest error next to the speedup in
  `log.txt`.
- One idea per commit and log entry, so each gain is measured on its own.
- Base decisions on `water16_def2svp_b2plyp`; profile on `water4` or
  `water8`, which fit in a 15-minute Nsight Compute job.

## 1. Keep the integrals of the B pass when one batch holds them all

On a 32 GB V100, all 1,360 auxiliary functions of `water16` fit in one batch
(the driver prints the batch count at startup). v1 still computes the
three-center integrals twice (steps 2 and 6) and the half-transformed
`(mu a|P)` twice (steps 3 and 7), because with many batches the first copy
is gone. With one batch, keep `A` and `T1` from the B pass, write
`Gamma[mu][nu][p]` into a separate buffer, and skip step 6 and the first
product of step 7. It costs one more `nao x nao x naux` buffer (1.74 GB for
`water16`) and removes the cost of step 6 entirely.

Status: done in v3 (log.txt) without the extra buffer: `Gamma[mu][nu][p]` overwrites
`A` only after its last use in step 7. The gradient pass runs the batches in
reverse order, so with many batches the last one of the B pass is reused as
well. Since v6 the kept half-transformed array is `(o nu|P)`, the occupied
index first.

## 2. Unroll the small integral classes

The lesson of sgX (log entries v2b and v2c there): with the angular momenta
known at compile time, full unrolling moved the per-thread arrays of the pp
and dd kernels from local memory into registers (dd: 52 ms to 14.5 ms on
water16).
In v1 the loops of `src/integrals.h` are deliberately not unrolled, because
unrolling every class up to (dd|f) with derivatives would make enormous
kernels. Unroll the small, frequent classes first (all-s and one-p classes),
check `ptxas` (registers, stack frame) in `make.out`, and keep the general
code for the rest. Count the tasks per class first: the s and p classes
dominate for water.

Status: not tried. After v4, v5, v8 and v12 (log.txt) the classes with s
and p auxiliary shells are 31 percent of the deriv3c kernel time on
`water16` (12 of 39 ms, nsys), and the f and d classes that dominate would
spill if unrolled.

## 3. Contract the density before the Hermite integrals (derivative kernel)

`shell_triple_3c_deriv` forms, for every function triple, six shifted
integrals from the Hermite integrals `W`. Contract first instead: for each
auxiliary component, `H_tuv = sum_ab G[a][b] E^{ab}_tuv` (and the same with
the shifted E coefficients for the derivative with respect to A), then
`sum_tuv H_tuv W_tuv`. The work per primitive triple drops from
(function pairs x terms) to (Hermite terms), about an order of magnitude for
the d and f classes. This is the standard structure of J-engine gradient
codes. Check it against `make test` first; the CPU shares the header.

Status: the auxiliary half is done. v5 differentiates with respect to the
auxiliary center by a Hermite index shift of the `W` that the derivative
with respect to A already needs, and v8 sums the bra factors of the three
derivative terms of a direction once (log.txt). The bra density per
primitive pair needs `ncart(LC) x (H(LAB) + 3 H(LAB + 1))` values per
thread, too many for registers in the classes that dominate.

## 4. Screen (shell pair, auxiliary shell) tasks

v1 computes every task of every surviving shell pair (8.3 million per pass
for `water16`), although the integrals of a compact pair with a distant
auxiliary function and the contributions of small `Gamma` blocks are
negligible. Skip a task when a bound on the integral times the largest
`|Gamma|` of its block is below a threshold, decided per block of threads so
no warp diverges (the sgX density screening, idea 2 there). A Schwarz-type
bound needs `(mu nu|mu nu)`; a cheaper estimate uses the primitive-pair
prefactor and the distance between the pair center and the auxiliary atom
(the Coulomb tail of a compact charge distribution). Report the skipped
fraction and the error.

Status: not done. A threshold on the integrals is a new approximation, which
needs agreement like idea 10.

## 5. Far-field Boys function

For `T = a |PC|^2 >= 45`, `F_n(T) = (2n-1)!! / 2^(n+1) sqrt(pi / T^(2n+1))`
to double precision: no `exp`, `erf` or series. sgX measured 87% of its Boys
evaluations in that range for water16 (idea 4 there); count it here with the
auxiliary exponents.

Status: not tried. The Boys function matters only in the small classes,
31 percent of the deriv3c kernel time on `water16` after v12.

## 6. Use the (i, j) symmetry of the pair loop

`(ia|jb) = (jb|ia)`: v1 forms `V` for every ordered pair (i, j), so half of
the first product of step 4 is redundant. Forming only `j <= i` blocks halves
it, but `Gh`, `P_vir` and `P_occ` then need the transposed contributions as
well. Step 4 is about 2.6 x 10^12 flop for `water16` (0.4 s at peak), so this
matters most for larger systems.

Status: not done. `Gh` and `P_vir` can be accumulated from the pairs
`j <= i` alone, but `P_occ` pairs `t_ij` with `t_il` for every `j` and `l`,
so the triangular loop would have to keep half of the amplitudes: 1.7 GB for
`water16`, 27 GB for `water32`.

## 7. Amplitude kernel: avoid the strided read

`amplitudes_kernel` reads `V[b][j][a]` for every `V[a][j][b]`: neighboring
threads read addresses `nact * nvir` doubles apart. Stage tiles of `V` in
shared memory and transpose there, or form `V` in the swapped order with a
second product if that turns out cheaper. Measure the kernel time per `i`
first; it may be small next to the products.

Status: done in v10 (log.txt), shared-memory tiles of 32 x 32; the kernel
went from 31 to 16 ms on `water16`.

## 8. Overlap with streams

Steps 2 and 6 (kernels) and steps 3 and 7 (cuBLAS) of consecutive batches
are independent, as are the products of consecutive `i` in step 4. With two
streams and double-buffered batch workspace, the integral kernels of batch
k + 1 run during the products of batch k. Only worth it when there are
several batches or when the kernels and the products take similar time.

Status: done for the class launches of the integral kernels in v7 (log.txt):
eight streams, deriv3c 1.45x faster on `water16`. The overlap of
consecutive pair-loop iterations (v11) gained 0.6 percent for two more
amplitude buffers and was not kept: the products already fill the GPU.

## 9. Larger systems

Memory grows as `nocc x nvir x naux` for `B` and as `nact x nvir^2` for each
of the three pair-loop buffers (3.4 GB each for 64 waters). Split the pair
loop into blocks of `j`, and keep `B` in pinned host memory and stream the
blocks it needs when it does not fit. This is what makes systems beyond
about 40 waters possible on one V100.

Status: measured, not done. `water24` and `water32` run on one 32 GB V100
(`water32` in two batches; the batch planner keeps the local memory of the
integral kernels free since the fix entry in log.txt). The persistent arrays
grow as about 163 KB x N^3 for N waters (`B`, `Gamma`, the pair-loop
buffers), so beyond about 56 waters they alone exceed 32 GB.

## 10. Lower precision for the pair loop (needs team agreement)

The V100 runs FP32 at twice the FP64 rate. MP2 correlation energies are
known to tolerate single-precision matrix products with a correction step
(Olivares-Amaya et al. 2010, J. Chem. Theory Comput., doi:10.1021/ct900543q).
It changes the numbers, so use it only with an error bound that keeps every
output inside the tolerance, and agree on it first.

Status: done as an opt-in flag, `dh_gpu --mixed` (log.txt "decision B"):
FP32 `V` and `Gh` products, without a correction step, everything else FP64.
FP64 stays the default with its `1e-8` check. The pair loop is 1.5x to 1.7x
faster on the V100 and the total 1.35x (water16) to 1.6x (water32); `E_PT2`
moves by 1.5e-7 and 7.6e-7 hartree and the complete gradient by 3.2e-9
(water16) and 7.3e-9 hartree/bohr (water32).

## Suggested order

1 (one change in the driver, large for `water16`), then profile. Then 2 and
3 for the integral kernels, 4 and 5 for the work they do, 7 and 8 for what
is left. 6 and 9 for larger systems. 10 only after discussion.
