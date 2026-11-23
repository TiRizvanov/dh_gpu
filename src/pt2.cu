// Elementwise kernels of the PT2 pair loop and of the gradient pass. The
// contractions around them are cuBLAS calls in dh_gpu.cu.

#include <algorithm>

#include "dh_gpu.h"

constexpr int THREADS_PER_BLOCK = 256;

// Amplitudes of the current occupied i from V[a][j][b] = (ia|jb):
//   t[a][j][b]  = V[a][j][b] / D,   D = e_i + e_j - e_a - e_b
//   Tt[a][j][b] = (c_os + c_ss) t[a][j][b] - c_ss t[b][j][a]
// and E_os += V t, E_ss += V (t - t^T). t[b][j][a] has the same denominator,
// so it comes from V[b][j][a] directly. A block takes a TILE x TILE tile of
// (a, b) for one j and stages the transposed tile V[b][j][a] in shared memory,
// so that every global read and write runs along b (or a) and is coalesced.
constexpr int TILE = 32;
constexpr int TILE_THREADS = 256;  // TILE columns x 8 rows; each thread takes TILE / 8 rows

// V is FP64, or FP32 with --mixed; then Tt is also written in FP32 (amp_t32) for the FP32 Gh product.
template <typename T>
__global__ void amplitudes_kernel(const T *__restrict__ V, const double *__restrict__ e_act,
                                  const double *__restrict__ e_vir, double e_i, int nact, int nvir, double c_os,
                                  double c_ss, double *__restrict__ amp, double *__restrict__ amp_t,
                                  float *__restrict__ amp_t32, double *energy)
{
    __shared__ double v_swap[TILE][TILE + 1];  // +1: no bank conflicts on the transposed read
    const int col = threadIdx.x % TILE;
    const int row0 = threadIdx.x / TILE;
    constexpr int ROW_STEP = TILE_THREADS / TILE;
    const int j = blockIdx.z;
    const int a0 = blockIdx.y * TILE;
    const int b0 = blockIdx.x * TILE;

    // v_swap[r][c] = V[b0 + r][j][a0 + c], read along a.
    for (int r = row0; r < TILE; r += ROW_STEP) {
        const int b = b0 + r;
        const int a = a0 + col;
        v_swap[r][col] = (b < nvir && a < nvir) ? V[((size_t)b * nact + j) * nvir + a] : 0.0;
    }
    __syncthreads();

    double e_os = 0.0;
    double e_ss = 0.0;
    const int b = b0 + col;
    for (int r = row0; r < TILE; r += ROW_STEP) {
        const int a = a0 + r;
        if (a < nvir && b < nvir) {
            const size_t idx = ((size_t)a * nact + j) * nvir + b;
            const double v = V[idx];
            const double denom = e_i + e_act[j] - e_vir[a] - e_vir[b];
            const double t_ab = v / denom;
            const double t_ba = v_swap[col][r] / denom;  // V[b][j][a] / D
            const double tt = (c_os + c_ss) * t_ab - c_ss * t_ba;
            amp[idx] = t_ab;
            amp_t[idx] = tt;
            if (amp_t32)
                amp_t32[idx] = (float)tt;
            e_os += v * t_ab;
            e_ss += v * (t_ab - t_ba);
        }
    }
    e_os = block_sum(e_os);
    e_ss = block_sum(e_ss);
    if (threadIdx.x == 0) {
        atomicAdd(&energy[0], e_os);
        atomicAdd(&energy[1], e_ss);
    }
}

void amplitudes_gpu(const DeviceData &gpu, double e_i)
{
    const int tiles = (gpu.nvir + TILE - 1) / TILE;
    const dim3 blocks(tiles, tiles, gpu.nact);
    const double *e_act = gpu.d_mo_energy + gpu.nfrozen;
    const double *e_vir = gpu.d_mo_energy + gpu.nocc;
    if (gpu.mixed)
        amplitudes_kernel<<<blocks, TILE_THREADS>>>(gpu.d_V32, e_act, e_vir, e_i, gpu.nact, gpu.nvir, gpu.c_os,
                                                    gpu.c_ss, gpu.d_amp, gpu.d_amp_t, gpu.d_amp_t32, gpu.d_energy);
    else
        amplitudes_kernel<<<blocks, TILE_THREADS>>>(gpu.d_V, e_act, e_vir, e_i, gpu.nact, gpu.nvir, gpu.c_os, gpu.c_ss,
                                                    gpu.d_amp, gpu.d_amp_t, nullptr, gpu.d_energy);
    CUDA_CHECK(cudaGetLastError());
}

template <typename From, typename To>
__global__ void convert_kernel(const From *__restrict__ in, size_t n, To *__restrict__ out)
{
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x)
        out[idx] = (To)in[idx];
}

template <typename From, typename To>
static void launch_convert(const From *d_in, size_t n, To *d_out)
{
    const int blocks = (int)std::min<size_t>((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, 65535);
    convert_kernel<<<blocks, THREADS_PER_BLOCK>>>(d_in, n, d_out);
    CUDA_CHECK(cudaGetLastError());
}

void convert_gpu(const double *d_in, size_t n, float *d_out) { launch_convert(d_in, n, d_out); }
void convert_gpu(const float *d_in, size_t n, double *d_out) { launch_convert(d_in, n, d_out); }

// out[(i1 * n0 + i0) * n2 + i2] = in[(i0 * n1 + i1) * n2 + i2], one thread per element.
__global__ void swap_leading_axes_kernel(const double *__restrict__ in, int n0, int n1, int n2,
                                         double *__restrict__ out)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n0 * n1 * n2)
        return;
    const int i2 = (int)(idx % n2);
    const size_t rest = idx / n2;
    const int i1 = (int)(rest % n1);
    const int i0 = (int)(rest / n1);
    out[((size_t)i1 * n0 + i0) * n2 + i2] = in[idx];
}

void swap_leading_axes_gpu(const double *d_in, int n0, int n1, int n2, double *d_out)
{
    const size_t n = (size_t)n0 * n1 * n2;
    const int blocks = (int)((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    swap_leading_axes_kernel<<<blocks, THREADS_PER_BLOCK>>>(d_in, n0, n1, n2, d_out);
    CUDA_CHECK(cudaGetLastError());
}
