// Three-center integrals on the GPU, one auxiliary batch at a time:
//   int3c:   A3[mu][nu][p] = (mu nu|P),                  P = p0 + p
//   deriv3c: grad += 4 sum_{mu nu P} Gamma^P_mu nu d(mu nu|P),
//            with Gamma^P_mu nu in the same layout as A3.
// deriv3c is the kernel to optimize (docs/problem.md).
//
// Mapping (v1): one thread per (orbital shell pair, auxiliary shell) task.
// One launch per class (l_i, l_j, l_P): blockIdx.y picks a shell pair of the
// class and the threads of a block take consecutive auxiliary shells of
// angular momentum l_P in the batch, so all threads of a block run the same
// loops and read the same pair data (broadcast loads). Consecutive auxiliary
// shells have consecutive functions, and P is the fastest index of A3, so the
// writes of a warp fall into a few cache lines.

#include <algorithm>

#include "dh_gpu.h"
#include "integrals.h"

constexpr int AUX_SHELLS_PER_BLOCK = 64;
constexpr int MAX_GRID_DIM_Y = 65535;  // CUDA limit on gridDim.y

template <int LA, int LB, int LC>
__global__ void int3c_kernel(const Shell *__restrict__ shells, const ShellPair *__restrict__ pairs, int npairs,
                             const PrimPair *__restrict__ prims, const double *__restrict__ hermite_E,
                             const Shell *__restrict__ aux_shells, int naux_shells,
                             const double *__restrict__ aux_exponents, const double *__restrict__ aux_coefficients,
                             int nao, int p0, int np, double *__restrict__ A3)
{
    constexpr int NB = ncart(LB);
    constexpr int NC = ncart(LC);
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= naux_shells)
        return;
    const Shell aux = aux_shells[c];
    const int p = aux.offset - p0;

    // Systems with more than 65535 pairs in a class reuse each block for several pairs.
    for (int ip = blockIdx.y; ip < npairs; ip += gridDim.y) {
        const ShellPair pair = pairs[ip];
        const int off_i = shells[pair.i].offset;
        const int off_j = shells[pair.j].offset;
        double out[ncart(LA) * NB * NC];
        shell_triple_3c<LA, LB, LC>(prims + pair.prim_offset, pair.nprim, hermite_E, aux, aux_exponents,
                                    aux_coefficients, out);
        // (mu nu|P) = (nu mu|P): each unordered pair fills both orders. For
        // pair.i == pair.j the two writes of a diagonal element coincide.
        for (int a = 0; a < ncart(LA); ++a) {
            for (int b = 0; b < NB; ++b) {
                double *ab = A3 + ((size_t)(off_i + a) * nao + off_j + b) * np + p;
                double *ba = A3 + ((size_t)(off_j + b) * nao + off_i + a) * np + p;
                for (int k = 0; k < NC; ++k) {
                    const double v = out[(a * NB + b) * NC + k];
                    ab[k] = v;
                    ba[k] = v;
                }
            }
        }
    }
}

template <int LA, int LB, int LC>
__global__ void deriv3c_kernel(const Shell *__restrict__ shells, const ShellPair *__restrict__ pairs, int npairs,
                               const PrimPair *__restrict__ prims, const double *__restrict__ hermite_E,
                               const Shell *__restrict__ aux_shells, int naux_shells,
                               const double *__restrict__ aux_exponents, const double *__restrict__ aux_coefficients,
                               int nao, int p0, int np, const double *__restrict__ gamma_ao, double *grad)
{
    constexpr int NB = ncart(LB);
    constexpr int NC = ncart(LC);
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    // Threads past the last shell take part in the block reductions with zeros.
    const bool active = c < naux_shells;
    const Shell aux = aux_shells[active ? c : 0];
    const int p = aux.offset - p0;

    for (int ip = blockIdx.y; ip < npairs; ip += gridDim.y) {
        const ShellPair pair = pairs[ip];
        const Shell si = shells[pair.i];
        const Shell sj = shells[pair.j];
        double dA[3] = {0.0, 0.0, 0.0};
        double dC[3] = {0.0, 0.0, 0.0};
        // Translational invariance: three centers on one atom add nothing.
        if (active && !(si.atom == sj.atom && si.atom == aux.atom)) {
            // (mu nu|P) = (nu mu|P): a pair of two shells carries Gamma_mu nu + Gamma_nu mu.
            double G[ncart(LA) * NB * NC];
            for (int a = 0; a < ncart(LA); ++a) {
                for (int b = 0; b < NB; ++b) {
                    const double *ab = gamma_ao + ((size_t)(si.offset + a) * nao + sj.offset + b) * np + p;
                    const double *ba = gamma_ao + ((size_t)(sj.offset + b) * nao + si.offset + a) * np + p;
                    for (int k = 0; k < NC; ++k)
                        G[(a * NB + b) * NC + k] = ab[k] + (pair.i != pair.j ? ba[k] : 0.0);
                }
            }
            shell_triple_3c_deriv<LA, LB, LC>(prims + pair.prim_offset, pair.nprim, hermite_E, aux, aux_exponents,
                                              aux_coefficients, G, dA, dC);
            // The auxiliary atom differs between threads: one atomic per component.
            for (int d = 0; d < 3; ++d)
                atomicAdd(&grad[3 * aux.atom + d], 4.0 * dC[d]);
        }
        // Both orbital atoms are the same for the whole block: reduce first.
        for (int d = 0; d < 3; ++d) {
            const double sum_a = block_sum(dA[d]);
            const double sum_b = block_sum(-dA[d] - dC[d]);
            if (threadIdx.x == 0) {
                atomicAdd(&grad[3 * si.atom + d], 4.0 * sum_a);
                atomicAdd(&grad[3 * sj.atom + d], 4.0 * sum_b);
            }
        }
    }
}

// The threads x blocks shape of one class launch, or false if the class is empty.
static bool launch_shape(int npairs, int nshells, dim3 &blocks, dim3 &threads)
{
    if (npairs == 0 || nshells == 0)
        return false;
    threads = dim3(AUX_SHELLS_PER_BLOCK);
    blocks = dim3((nshells + AUX_SHELLS_PER_BLOCK - 1) / AUX_SHELLS_PER_BLOCK, std::min(npairs, MAX_GRID_DIM_Y));
    return true;
}

template <int LA, int LB, int LC>
static void launch_int3c(const DeviceData &gpu, const AuxBatch &batch)
{
    const int pair0 = gpu.class_offset[pair_class(LA, LB)];
    const int npairs = gpu.class_offset[pair_class(LA, LB) + 1] - pair0;
    const int shell0 = batch.l_offset[LC];
    const int nshells = batch.l_offset[LC + 1] - shell0;
    dim3 blocks, threads;
    if (!launch_shape(npairs, nshells, blocks, threads))
        return;
    int3c_kernel<LA, LB, LC><<<blocks, threads>>>(gpu.d_shells, gpu.d_pairs + pair0, npairs, gpu.d_prims,
                                                  gpu.d_hermite_E, gpu.d_aux_shells + shell0, nshells,
                                                  gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.nao, batch.p0,
                                                  batch.p1 - batch.p0, gpu.d_A3);
    CUDA_CHECK(cudaGetLastError());
}

template <int LA, int LB, int LC>
static void launch_deriv3c(const DeviceData &gpu, const AuxBatch &batch)
{
    const int pair0 = gpu.class_offset[pair_class(LA, LB)];
    const int npairs = gpu.class_offset[pair_class(LA, LB) + 1] - pair0;
    const int shell0 = batch.l_offset[LC];
    const int nshells = batch.l_offset[LC + 1] - shell0;
    dim3 blocks, threads;
    if (!launch_shape(npairs, nshells, blocks, threads))
        return;
    deriv3c_kernel<LA, LB, LC><<<blocks, threads>>>(gpu.d_shells, gpu.d_pairs + pair0, npairs, gpu.d_prims,
                                                    gpu.d_hermite_E, gpu.d_aux_shells + shell0, nshells,
                                                    gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.nao, batch.p0,
                                                    batch.p1 - batch.p0, gpu.d_A3, gpu.d_grad);
    CUDA_CHECK(cudaGetLastError());
}

// All auxiliary angular momenta for one orbital pair class.
template <int LA, int LB>
static void int3c_pair_class(const DeviceData &gpu, const AuxBatch &batch)
{
    static_assert(LMAX_AUX == 3, "add the launches for the new auxiliary angular momenta");
    launch_int3c<LA, LB, 0>(gpu, batch);
    launch_int3c<LA, LB, 1>(gpu, batch);
    launch_int3c<LA, LB, 2>(gpu, batch);
    launch_int3c<LA, LB, 3>(gpu, batch);
}

template <int LA, int LB>
static void deriv3c_pair_class(const DeviceData &gpu, const AuxBatch &batch)
{
    launch_deriv3c<LA, LB, 0>(gpu, batch);
    launch_deriv3c<LA, LB, 1>(gpu, batch);
    launch_deriv3c<LA, LB, 2>(gpu, batch);
    launch_deriv3c<LA, LB, 3>(gpu, batch);
}

void int3c_batch_gpu(const DeviceData &gpu, const AuxBatch &batch)
{
    static_assert(LMAX == 2, "add the launches for the new orbital pair classes");
    // Screened-out shell pairs are never written: their integrals are zero.
    CUDA_CHECK(cudaMemset(gpu.d_A3, 0, (size_t)gpu.nao * gpu.nao * (batch.p1 - batch.p0) * sizeof(double)));
    int3c_pair_class<0, 0>(gpu, batch);
    int3c_pair_class<1, 0>(gpu, batch);
    int3c_pair_class<1, 1>(gpu, batch);
    int3c_pair_class<2, 0>(gpu, batch);
    int3c_pair_class<2, 1>(gpu, batch);
    int3c_pair_class<2, 2>(gpu, batch);
}

void deriv3c_batch_gpu(const DeviceData &gpu, const AuxBatch &batch)
{
    // All classes add into the same gradient with atomicAdd, so their order does not matter.
    deriv3c_pair_class<0, 0>(gpu, batch);
    deriv3c_pair_class<1, 0>(gpu, batch);
    deriv3c_pair_class<1, 1>(gpu, batch);
    deriv3c_pair_class<2, 0>(gpu, batch);
    deriv3c_pair_class<2, 1>(gpu, batch);
    deriv3c_pair_class<2, 2>(gpu, batch);
}
