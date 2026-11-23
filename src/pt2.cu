// Elementwise kernels of the PT2 pair loop and of the gradient pass. The
// contractions around them are cuBLAS calls in dh_gpu.cu.

#include "dh_gpu.h"

constexpr int THREADS_PER_BLOCK = 256;

// One thread per (a, j, b) for the current occupied i, V[a][j][b] = (ia|jb):
//   t[a][j][b]  = V[a][j][b] / D,   D = e_i + e_j - e_a - e_b
//   Tt[a][j][b] = (c_os + c_ss) t[a][j][b] - c_ss t[b][j][a]
// written in [a][j][b] order (amp, amp_t) and in [j][a][b] order (amp_p,
// amp_tp), and E_os += V t, E_ss += V (t - t^T). t[b][j][a] has the same
// denominator, so it comes from V[b][j][a] directly. That read is strided by
// nact * nvir between neighboring threads.
__global__ void amplitudes_kernel(const double *__restrict__ V, const double *__restrict__ e_act,
                                  const double *__restrict__ e_vir, double e_i, int nact, int nvir, double c_os,
                                  double c_ss, double *__restrict__ amp, double *__restrict__ amp_t,
                                  double *__restrict__ amp_p, double *__restrict__ amp_tp, double *energy)
{
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    double e_os = 0.0;
    double e_ss = 0.0;
    if (idx < (size_t)nvir * nact * nvir) {
        const int b = (int)(idx % nvir);
        const size_t aj = idx / nvir;
        const int j = (int)(aj % nact);
        const int a = (int)(aj / nact);
        const double v = V[idx];
        const double v_swap = V[((size_t)b * nact + j) * nvir + a];
        const double denom = e_i + e_act[j] - e_vir[a] - e_vir[b];
        const double t_ab = v / denom;
        const double t_ba = v_swap / denom;
        const double tt = (c_os + c_ss) * t_ab - c_ss * t_ba;
        const size_t perm = ((size_t)j * nvir + a) * nvir + b;
        amp[idx] = t_ab;
        amp_t[idx] = tt;
        amp_p[perm] = t_ab;
        amp_tp[perm] = tt;
        e_os = v * t_ab;
        e_ss = v * (t_ab - t_ba);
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
    const size_t n = (size_t)gpu.nvir * gpu.nact * gpu.nvir;
    const int blocks = (int)((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK);
    amplitudes_kernel<<<blocks, THREADS_PER_BLOCK>>>(gpu.d_V, gpu.d_mo_energy + gpu.nfrozen, gpu.d_mo_energy + gpu.nocc,
                                                     e_i, gpu.nact, gpu.nvir, gpu.c_os, gpu.c_ss, gpu.d_amp,
                                                     gpu.d_amp_t, gpu.d_amp_p, gpu.d_amp_tp, gpu.d_energy);
    CUDA_CHECK(cudaGetLastError());
}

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
