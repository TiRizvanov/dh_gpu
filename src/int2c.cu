// Two-center integrals of the auxiliary basis on the GPU:
//   metric:  J[P][Q] = (P|Q)
//   deriv2c: grad += -2 sum_PQ gamma_PQ d(P|Q)
// One thread per ordered pair of auxiliary shells (c, d): blockIdx.y picks c
// among the shells of angular momentum LC, the threads of a block take
// consecutive shells d of angular momentum LD. One launch per (LC, LD), on the
// class streams (dh_gpu.h). The metric is small (naux^2), so both orders of
// every pair are computed.

#include <algorithm>

#include "dh_gpu.h"
#include "integrals.h"

constexpr int AUX_SHELLS_PER_BLOCK = 64;
constexpr int MAX_GRID_DIM_Y = 65535;

template <int LC, int LD>
__global__ void metric_kernel(const Shell *__restrict__ shells_c, int nc, const Shell *__restrict__ shells_d, int nd,
                              const double *__restrict__ aux_exponents, const double *__restrict__ aux_coefficients,
                              int naux, double *__restrict__ J)
{
    constexpr int ND = ncart(LD);
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= nd)
        return;
    const Shell sd = shells_d[d];
    for (int c = blockIdx.y; c < nc; c += gridDim.y) {
        const Shell sc = shells_c[c];
        double out[ncart(LC) * ND];
        shell_pair_2c<LC, LD>(sc, sd, aux_exponents, aux_coefficients, out);
        for (int kc = 0; kc < ncart(LC); ++kc)
            for (int kd = 0; kd < ND; ++kd)
                J[(size_t)(sc.offset + kc) * naux + sd.offset + kd] = out[kc * ND + kd];
    }
}

template <int LC, int LD>
__global__ void deriv2c_kernel(const Shell *__restrict__ shells_c, int nc, const Shell *__restrict__ shells_d, int nd,
                               const double *__restrict__ aux_exponents, const double *__restrict__ aux_coefficients,
                               int naux, const double *__restrict__ gamma2, double *grad)
{
    constexpr int ND = ncart(LD);
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= nd)
        return;
    const Shell sd = shells_d[d];
    for (int c = blockIdx.y; c < nc; c += gridDim.y) {
        const Shell sc = shells_c[c];
        // Two centers on one atom add nothing (translational invariance).
        if (sc.atom == sd.atom)
            continue;
        double G[ncart(LC) * ND];
        for (int kc = 0; kc < ncart(LC); ++kc)
            for (int kd = 0; kd < ND; ++kd)
                G[kc * ND + kd] = gamma2[(size_t)(sc.offset + kc) * naux + sd.offset + kd];
        double dC[3] = {0.0, 0.0, 0.0};
        shell_pair_2c_deriv<LC, LD>(sc, sd, aux_exponents, aux_coefficients, G, dC);
        // d/dD = -d/dC; every ordered pair is visited once.
        for (int x = 0; x < 3; ++x) {
            atomicAdd(&grad[3 * sc.atom + x], -2.0 * dC[x]);
            atomicAdd(&grad[3 * sd.atom + x], 2.0 * dC[x]);
        }
    }
}

// Shells of angular momentum l: first index and count.
static void l_range(const DeviceData &gpu, int l, int &first, int &count)
{
    first = gpu.aux_l_offset[l];
    count = gpu.aux_l_offset[l + 1] - first;
}

template <int LC, int LD>
static void launch_metric(const DeviceData &gpu, int &launch)
{
    int c0, nc, d0, nd;
    l_range(gpu, LC, c0, nc);
    l_range(gpu, LD, d0, nd);
    if (nc == 0 || nd == 0)
        return;
    const dim3 threads(AUX_SHELLS_PER_BLOCK);
    const dim3 blocks((nd + AUX_SHELLS_PER_BLOCK - 1) / AUX_SHELLS_PER_BLOCK, std::min(nc, MAX_GRID_DIM_Y));
    metric_kernel<LC, LD><<<blocks, threads, 0, next_class_stream(gpu, launch)>>>(
        gpu.d_aux_shells + c0, nc, gpu.d_aux_shells + d0, nd, gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.naux,
        gpu.d_metric);
    CUDA_CHECK(cudaGetLastError());
}

template <int LC, int LD>
static void launch_deriv2c(const DeviceData &gpu, int &launch)
{
    int c0, nc, d0, nd;
    l_range(gpu, LC, c0, nc);
    l_range(gpu, LD, d0, nd);
    if (nc == 0 || nd == 0)
        return;
    const dim3 threads(AUX_SHELLS_PER_BLOCK);
    const dim3 blocks((nd + AUX_SHELLS_PER_BLOCK - 1) / AUX_SHELLS_PER_BLOCK, std::min(nc, MAX_GRID_DIM_Y));
    deriv2c_kernel<LC, LD><<<blocks, threads, 0, next_class_stream(gpu, launch)>>>(
        gpu.d_aux_shells + c0, nc, gpu.d_aux_shells + d0, nd, gpu.d_aux_exponents, gpu.d_aux_coefficients, gpu.naux,
        gpu.d_gamma2, gpu.d_grad);
    CUDA_CHECK(cudaGetLastError());
}

// One row of classes, the costly (high l) ones first, on the class streams.
template <int LC>
static void metric_row(const DeviceData &gpu, int &launch)
{
    static_assert(LMAX_AUX == 3, "add the launches for the new auxiliary angular momenta");
    launch_metric<LC, 3>(gpu, launch);
    launch_metric<LC, 2>(gpu, launch);
    launch_metric<LC, 1>(gpu, launch);
    launch_metric<LC, 0>(gpu, launch);
}

template <int LC>
static void deriv2c_row(const DeviceData &gpu, int &launch)
{
    launch_deriv2c<LC, 3>(gpu, launch);
    launch_deriv2c<LC, 2>(gpu, launch);
    launch_deriv2c<LC, 1>(gpu, launch);
    launch_deriv2c<LC, 0>(gpu, launch);
}

void metric_gpu(const DeviceData &gpu)
{
    int launch = 0;
    metric_row<3>(gpu, launch);
    metric_row<2>(gpu, launch);
    metric_row<1>(gpu, launch);
    metric_row<0>(gpu, launch);
}

void deriv2c_gpu(const DeviceData &gpu)
{
    int launch = 0;
    deriv2c_row<3>(gpu, launch);
    deriv2c_row<2>(gpu, launch);
    deriv2c_row<1>(gpu, launch);
    deriv2c_row<0>(gpu, launch);
}

template <int LC, int LD>
static size_t pair_local_bytes()
{
    cudaFuncAttributes metric, derivatives;
    CUDA_CHECK(cudaFuncGetAttributes(&metric, metric_kernel<LC, LD>));
    CUDA_CHECK(cudaFuncGetAttributes(&derivatives, deriv2c_kernel<LC, LD>));
    return std::max(metric.localSizeBytes, derivatives.localSizeBytes);
}

template <int LC>
static size_t row_local_bytes()
{
    return std::max({pair_local_bytes<LC, 0>(), pair_local_bytes<LC, 1>(), pair_local_bytes<LC, 2>(),
                     pair_local_bytes<LC, 3>()});
}

size_t int2c_local_bytes()
{
    return std::max({row_local_bytes<0>(), row_local_bytes<1>(), row_local_bytes<2>(), row_local_bytes<3>()});
}
