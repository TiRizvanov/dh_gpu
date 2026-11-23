// Three-center integrals on the GPU, one auxiliary batch at a time:
//   int3c:   A3[mu][nu][p] = (mu nu|P),                  P = p0 + p
//   deriv3c: grad += 4 sum_{mu nu P} Gamma^P_mu nu d(mu nu|P),
//            with Gamma^P_mu nu in the same layout as A3.
// deriv3c is the kernel to optimize (docs/problem.md).
//
// Mapping: one thread per (orbital shell pair, auxiliary shell) task, one
// launch per class (l_i, l_j, l_P), one warp per block. The auxiliary shells
// of angular momentum l_P in the batch are cut into segments of seg
// consecutive shells (32, or 16 or 8 when the batch has few of them, as for
// the 16 f shells of water16), and a warp takes 32 / seg shell pairs times one
// segment: blockIdx.x picks the segment, blockIdx.y the group of pairs. The
// lanes of a segment run the same loops and read the same pair data
// (broadcast loads), and make_pair_data orders the pairs of a class by
// primitive count, so the pairs of one warp have loops of similar length.
// Consecutive auxiliary shells have consecutive functions, and P is the
// fastest index of A3, so the writes of a segment fall into a few cache lines.
// deriv3c takes the auxiliary shells one primitive at a time
// (launch_deriv3c), and the class launches run concurrently on the class
// streams (dh_gpu.h).

#include <algorithm>

#include "dh_gpu.h"
#include "integrals.h"

constexpr int WARP_SIZE = 32;
constexpr int MAX_GRID_DIM_Y = 65535;  // CUDA limit on gridDim.y

// Lanes per shell pair: the smallest of 32, 16, 8 that still holds the
// auxiliary shells of the launch.
static int segment_width(int nshells)
{
    int seg = WARP_SIZE;
    while (seg > 8 && nshells <= seg / 2)
        seg /= 2;
    return seg;
}

// Sum of v over the seg lanes of a segment, valid in its first lane. Every
// lane of the warp must call it; seg is a power of two dividing 32.
__device__ inline double segment_sum(double v, int seg)
{
    for (int offset = seg / 2; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset, seg);
    return v;
}

template <int LA, int LB, int LC>
__global__ void int3c_kernel(const Shell *__restrict__ shells, const ShellPair *__restrict__ pairs, int npairs,
                             const PrimPair *__restrict__ prims, const double *__restrict__ hermite_E,
                             const Shell *__restrict__ aux_shells, int naux_shells,
                             const double *__restrict__ aux_exponents, const double *__restrict__ aux_coefficients,
                             int nao, int p0, int np, int seg, double *__restrict__ A3)
{
    constexpr int NB = ncart(LB);
    constexpr int NC = ncart(LC);
    const int c = blockIdx.x * seg + threadIdx.x % seg;
    if (c >= naux_shells)
        return;
    const Shell aux = aux_shells[c];
    const int p = aux.offset - p0;
    const int pairs_per_warp = WARP_SIZE / seg;

    // Systems with more pairs than fit in gridDim.y reuse each warp for several groups.
    for (int ip = blockIdx.y * pairs_per_warp + threadIdx.x / seg; ip < npairs; ip += gridDim.y * pairs_per_warp) {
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
                               int nao, int p0, int np, int seg, const double *__restrict__ gamma_ao, double *grad)
{
    constexpr int NB = ncart(LB);
    constexpr int NC = ncart(LC);
    const int c = blockIdx.x * seg + threadIdx.x % seg;
    const int pairs_per_warp = WARP_SIZE / seg;
    // Lanes past the last shell or pair take part in the segment sums with zeros.
    const Shell aux = aux_shells[min(c, naux_shells - 1)];
    const int p = aux.offset - p0;

    for (int ip0 = blockIdx.y * pairs_per_warp; ip0 < npairs; ip0 += gridDim.y * pairs_per_warp) {
        const int ip = ip0 + threadIdx.x / seg;
        const bool has_pair = ip < npairs;
        const ShellPair pair = pairs[min(ip, npairs - 1)];
        const Shell si = shells[pair.i];
        const Shell sj = shells[pair.j];
        double dA[3] = {0.0, 0.0, 0.0};
        double dC[3] = {0.0, 0.0, 0.0};
        // Translational invariance: three centers on one atom add nothing.
        if (has_pair && c < naux_shells && !(si.atom == sj.atom && si.atom == aux.atom)) {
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
            // The auxiliary atom differs between lanes: one atomic per component.
            for (int d = 0; d < 3; ++d)
                atomicAdd(&grad[3 * aux.atom + d], 4.0 * dC[d]);
        }
        // Both orbital atoms are the same for the lanes of a segment: reduce first.
        for (int d = 0; d < 3; ++d) {
            const double sum_a = segment_sum(dA[d], seg);
            const double sum_b = segment_sum(-dA[d] - dC[d], seg);
            if (has_pair && threadIdx.x % seg == 0) {
                atomicAdd(&grad[3 * si.atom + d], 4.0 * sum_a);
                atomicAdd(&grad[3 * sj.atom + d], 4.0 * sum_b);
            }
        }
    }
}

// The warps of one class launch and the segment width, or false if the class is empty.
static bool launch_shape(int npairs, int nshells, dim3 &blocks, dim3 &threads, int &seg)
{
    if (npairs == 0 || nshells == 0)
        return false;
    seg = segment_width(nshells);
    const int pairs_per_warp = WARP_SIZE / seg;
    threads = dim3(WARP_SIZE);
    blocks = dim3((nshells + seg - 1) / seg, std::min((npairs + pairs_per_warp - 1) / pairs_per_warp, MAX_GRID_DIM_Y));
    return true;
}

template <int LA, int LB, int LC>
static void launch_int3c(const DeviceData &gpu, const AuxBatch &batch, int &launch)
{
    const int pair0 = gpu.class_offset[pair_class(LA, LB)];
    const int npairs = gpu.class_offset[pair_class(LA, LB) + 1] - pair0;
    const int shell0 = batch.l_offset[LC];
    const int nshells = batch.l_offset[LC + 1] - shell0;
    dim3 blocks, threads;
    int seg;
    if (!launch_shape(npairs, nshells, blocks, threads, seg))
        return;
    int3c_kernel<LA, LB, LC><<<blocks, threads, 0, next_class_stream(gpu, launch)>>>(
        gpu.d_shells, gpu.d_pairs + pair0, npairs, gpu.d_prims, gpu.d_hermite_E, gpu.d_aux_shells + shell0, nshells,
        gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.nao, batch.p0, batch.p1 - batch.p0, seg, gpu.d_A3);
    CUDA_CHECK(cudaGetLastError());
}

// deriv3c differentiates against the one-primitive auxiliary shells: the derivative is linear in
// the auxiliary function and every lane adds into the gradient, so the primitives of a contracted
// shell (3 per f shell of def2-SVP-RI) run on separate lanes instead of one after another.
template <int LA, int LB, int LC>
static void launch_deriv3c(const DeviceData &gpu, const AuxBatch &batch, int &launch)
{
    const int pair0 = gpu.class_offset[pair_class(LA, LB)];
    const int npairs = gpu.class_offset[pair_class(LA, LB) + 1] - pair0;
    const int prim0 = gpu.aux_prim_first[batch.l_offset[LC]];
    const int nprims = gpu.aux_prim_first[batch.l_offset[LC + 1]] - prim0;
    dim3 blocks, threads;
    int seg;
    if (!launch_shape(npairs, nprims, blocks, threads, seg))
        return;
    deriv3c_kernel<LA, LB, LC><<<blocks, threads, 0, next_class_stream(gpu, launch)>>>(
        gpu.d_shells, gpu.d_pairs + pair0, npairs, gpu.d_prims, gpu.d_hermite_E, gpu.d_aux_prim_shells + prim0, nprims,
        gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.nao, batch.p0, batch.p1 - batch.p0, seg, gpu.d_A3,
        gpu.d_grad);
    CUDA_CHECK(cudaGetLastError());
}

// All orbital pair classes for one auxiliary angular momentum, the costly ones
// first. The callers go from f down to s, so the long f launches start first,
// each on its own stream.
template <int LC>
static void int3c_aux_class(const DeviceData &gpu, const AuxBatch &batch, int &launch)
{
    static_assert(LMAX == 2, "add the launches for the new orbital pair classes");
    launch_int3c<2, 2, LC>(gpu, batch, launch);
    launch_int3c<2, 1, LC>(gpu, batch, launch);
    launch_int3c<2, 0, LC>(gpu, batch, launch);
    launch_int3c<1, 1, LC>(gpu, batch, launch);
    launch_int3c<1, 0, LC>(gpu, batch, launch);
    launch_int3c<0, 0, LC>(gpu, batch, launch);
}

template <int LC>
static void deriv3c_aux_class(const DeviceData &gpu, const AuxBatch &batch, int &launch)
{
    launch_deriv3c<2, 2, LC>(gpu, batch, launch);
    launch_deriv3c<2, 1, LC>(gpu, batch, launch);
    launch_deriv3c<2, 0, LC>(gpu, batch, launch);
    launch_deriv3c<1, 1, LC>(gpu, batch, launch);
    launch_deriv3c<1, 0, LC>(gpu, batch, launch);
    launch_deriv3c<0, 0, LC>(gpu, batch, launch);
}

void int3c_batch_gpu(const DeviceData &gpu, const AuxBatch &batch)
{
    static_assert(LMAX_AUX == 3, "add the launches for the new auxiliary angular momenta");
    // Screened-out shell pairs are never written: their integrals are zero.
    CUDA_CHECK(cudaMemset(gpu.d_A3, 0, (size_t)gpu.nao * gpu.nao * (batch.p1 - batch.p0) * sizeof(double)));
    int launch = 0;
    int3c_aux_class<3>(gpu, batch, launch);
    int3c_aux_class<2>(gpu, batch, launch);
    int3c_aux_class<1>(gpu, batch, launch);
    int3c_aux_class<0>(gpu, batch, launch);
}

void deriv3c_batch_gpu(const DeviceData &gpu, const AuxBatch &batch)
{
    // All classes add into the same gradient with atomicAdd, so their order does not matter.
    int launch = 0;
    deriv3c_aux_class<3>(gpu, batch, launch);
    deriv3c_aux_class<2>(gpu, batch, launch);
    deriv3c_aux_class<1>(gpu, batch, launch);
    deriv3c_aux_class<0>(gpu, batch, launch);
}

template <int LA, int LB, int LC>
static size_t class_local_bytes()
{
    cudaFuncAttributes integrals, derivatives;
    CUDA_CHECK(cudaFuncGetAttributes(&integrals, int3c_kernel<LA, LB, LC>));
    CUDA_CHECK(cudaFuncGetAttributes(&derivatives, deriv3c_kernel<LA, LB, LC>));
    return std::max(integrals.localSizeBytes, derivatives.localSizeBytes);
}

template <int LC>
static size_t aux_class_local_bytes()
{
    return std::max({class_local_bytes<2, 2, LC>(), class_local_bytes<2, 1, LC>(), class_local_bytes<2, 0, LC>(),
                     class_local_bytes<1, 1, LC>(), class_local_bytes<1, 0, LC>(), class_local_bytes<0, 0, LC>()});
}

size_t int3c_local_bytes()
{
    return std::max({aux_class_local_bytes<3>(), aux_class_local_bytes<2>(), aux_class_local_bytes<1>(),
                     aux_class_local_bytes<0>()});
}
