# Optimization ideas

Each idea below is a change to the v1 GPU code with the reason it should
help and how to check it. Read [problem.md](problem.md) first. Nothing here
has been measured on a GPU yet: profile v1 (`scripts/profile_gpu.sbatch`)
before choosing, and log every step (README, "Workflow").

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

Done in v3 (log.txt) without the extra buffer: `Gamma[mu][nu][p]` overwrites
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

## 3. Contract the density before the Hermite integrals (derivative kernel)

`shell_triple_3c_deriv` forms, for every function triple, six shifted
integrals from the Hermite integrals `W`. Contract first instead: for each
auxiliary component, `H_tuv = sum_ab G[a][b] E^{ab}_tuv` (and the same with
the shifted E coefficients for the derivative with respect to A), then
`sum_tuv H_tuv W_tuv`. The work per primitive triple drops from
(function pairs x terms) to (Hermite terms), about an order of magnitude for
the d and f classes. This is the standard structure of J-engine gradient
codes. Check it against `make test` first; the CPU shares the header.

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

## 5. Far-field Boys function

For `T = a |PC|^2 >= 45`, `F_n(T) = (2n-1)!! / 2^(n+1) sqrt(pi / T^(2n+1))`
to double precision: no `exp`, `erf` or series. sgX measured 87% of its Boys
evaluations in that range for water16 (idea 4 there); count it here with the
auxiliary exponents.

## 6. Use the (i, j) symmetry of the pair loop

`(ia|jb) = (jb|ia)`: v1 forms `V` for every ordered pair (i, j), so half of
the first product of step 4 is redundant. Forming only `j <= i` blocks halves
it, but `Gh`, `P_vir` and `P_occ` then need the transposed contributions as
well. Step 4 is about 2.6 x 10^12 flop for `water16` (0.4 s at peak), so this
matters most for larger systems.

## 7. Amplitude kernel: avoid the strided read

`amplitudes_kernel` reads `V[b][j][a]` for every `V[a][j][b]`: neighboring
threads read addresses `nact * nvir` doubles apart. Stage tiles of `V` in
shared memory and transpose there, or form `V` in the swapped order with a
second product if that turns out cheaper. Measure the kernel time per `i`
first; it may be small next to the products.

## 8. Overlap with streams

Steps 2 and 6 (kernels) and steps 3 and 7 (cuBLAS) of consecutive batches
are independent, as are the products of consecutive `i` in step 4. With two
streams and double-buffered batch workspace, the integral kernels of batch
k + 1 run during the products of batch k. Only worth it when there are
several batches or when the kernels and the products take similar time.

## 9. Larger systems

Memory grows as `nocc x nvir x naux` for `B` and as `nact x nvir^2` for each
of the three pair-loop buffers (3.4 GB each for 64 waters). Split the pair
loop into blocks of `j`, and keep `B` in pinned host memory and stream the
blocks it needs when it does not fit. This is what makes systems beyond
about 40 waters possible on one V100.

## 10. Lower precision for the pair loop (needs team agreement)

The V100 runs FP32 at twice the FP64 rate. MP2 correlation energies are
known to tolerate single-precision matrix products with a correction step
(Olivares-Amaya et al. 2010, J. Chem. Theory Comput., doi:10.1021/ct900543q).
It changes the numbers, so use it only with an error bound that keeps every
output inside the tolerance, and agree on it first.

## Suggested order

1 (one change in the driver, large for `water16`), then profile. Then 2 and
3 for the integral kernels, 4 and 5 for the work they do, 7 and 8 for what
is left. 6 and 9 for larger systems. 10 only after discussion.
