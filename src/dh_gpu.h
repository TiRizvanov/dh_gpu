// What the GPU files share: error checks, the device data, row-major cuBLAS
// wrappers, a block reduction and the kernel entry points.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cublas_v2.h>
#include <cusolverDn.h>

#include "common.h"
#include "system.h"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = (call); \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CUBLAS_CHECK(call) \
    do { \
        cublasStatus_t status = (call); \
        if (status != CUBLAS_STATUS_SUCCESS) { \
            fprintf(stderr, "cuBLAS error at %s:%d: status %d\n", __FILE__, __LINE__, (int)status); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

#define CUSOLVER_CHECK(call) \
    do { \
        cusolverStatus_t status = (call); \
        if (status != CUSOLVER_STATUS_SUCCESS) { \
            fprintf(stderr, "cuSOLVER error at %s:%d: status %d\n", __FILE__, __LINE__, (int)status); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Streams for the class launches of the integral kernels (int2c.cu, int3c.cu):
// most classes alone fill only a few SMs, so they run concurrently.
constexpr int NCLASS_STREAMS = 8;

// Device copies of the inputs and the work arrays (d_ = device memory).
// Arrays are row-major like their host counterparts; index
// names as in docs/problem.md.
struct DeviceData {
    int nao;
    int naux;
    int nmo;
    int nocc;
    int nfrozen;
    int nact;
    int nvir;
    int natoms;
    double c_os;
    double c_ss;
    int class_offset[NPAIR_CLASSES + 1];  // d_pairs is ordered by class, as PairData::pairs
    int aux_l_offset[LMAX_AUX + 2];       // d_aux_shells is ordered by l, as System::aux_shells
    int max_batch;                        // largest auxiliary batch, functions

    // Basis and pair data, uploaded once.
    Shell *d_shells;
    ShellPair *d_pairs;
    PrimPair *d_prims;
    double *d_hermite_E;
    Shell *d_aux_shells;
    // The auxiliary shells cut into one-primitive shells with the same functions and center, in
    // the same order: shell s gives aux_prim_first[s] .. aux_prim_first[s + 1] - 1. deriv3c
    // differentiates against them, a lane each.
    Shell *d_aux_prim_shells;
    std::vector<int> aux_prim_first;
    double *d_aux_exponents;
    double *d_aux_coefficients;
    double *d_mo_coeff;   // nao x nmo
    double *d_mo_energy;  // nmo

    // Arrays that live through one PT2 build.
    double *d_metric;  // naux x naux: (P|Q), then L of (P|Q) = L L^T (cuSOLVER, column-major lower)
    double *d_B;       // nocc x nvir x naux: (oa|P), then B = L^-1 (oa|P)
    double *d_gamma3;  // nact x nvir x naux: Gh, then Gamma = L^-T Gh
    double *d_gamma2;  // naux x naux: gamma_PQ
    double *d_V;       // nvir x nact x nvir: (ia|jb) of the current i, [a][j][b] (FP64 only)
    double *d_amp;     // t,  [a][j][b]
    double *d_amp_t;   // Tt, [a][j][b]
    double *d_p_occ_a; // nvir x nact x nact: sum_i sum_b Tt[a][j][b] t[a][l][b], P_occ before the sum over a
    double *d_ones;    // nvir ones, the vector of that sum
    double *d_p_occ;   // nact x nact
    double *d_p_vir;   // nvir x nvir
    // --mixed: the V and Gh products of the pair loop in FP32, everything else in FP64.
    bool mixed;
    float *d_B32;      // nact x nvir x naux: the active rows of B
    float *d_V32;      // nvir x nact x nvir: (ia|jb) of the current i
    float *d_amp_t32;  // Tt, [a][j][b]
    float *d_gh32;     // nvir x naux: Gh of the current i
    double *d_X;       // nao x nact
    double *d_Z;       // nao x nvir
    double *d_y_occ;   // nmo x nact
    double *d_y_vir;   // nmo x nvir
    double *d_grad;    // natoms x 3
    double *d_energy;  // E_os, E_ss

    // Workspace of one auxiliary batch of np <= max_batch functions.
    double *d_A3;  // nao x nao x np: (mu nu|P), later Gamma^P_mu nu
    double *d_Ho;  // nocc x nao x np: (o nu|P); its active rows are (i nu|P)
    double *d_Rb;  // nocc x nvir x np: (oa|P)
    double *d_H;   // nao x nact x np: (mu i|P), the active rows of Ho in [mu][i][p] order
    double *d_Gb;  // nact x nvir x np: Gamma^P_ia of the batch
    double *d_GbT; // nvir x nact x np: the same, [a][i][p]
    double *d_G2;  // nact x nao x np: sum_a C_nu,a Gamma^P_ia

    double *d_solver_work;
    int solver_lwork;
    int *d_info;
    cublasHandle_t cublas;
    cusolverDnHandle_t cusolver;
    // Blocking streams (cudaStreamCreate): they synchronize with the legacy default stream
    // of cuBLAS and the step timer, so a class launch starts after the default-stream work
    // before it and the next default-stream operation waits for every class launch.
    cudaStream_t class_streams[NCLASS_STREAMS];
};

// The stream of the next class launch, round-robin.
inline cudaStream_t next_class_stream(const DeviceData &gpu, int &launch)
{
    return gpu.class_streams[launch++ % NCLASS_STREAMS];
}

// Row-major C (m x n) = alpha op(A) op(B) + beta C with op(A) m x k and
// op(B) k x n; lda, ldb, ldc are row lengths. cuBLAS is column-major, and a
// row-major matrix read as column-major is its transpose, so this is the
// column-major product C^T = op(B)^T op(A)^T of the same buffers.
inline void gemm_rm(cublasHandle_t handle, bool trans_a, bool trans_b, int m, int n, int k, double alpha,
                    const double *A, int lda, const double *B, int ldb, double beta, double *C, int ldc)
{
    CUBLAS_CHECK(cublasDgemm(handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k,
                             &alpha, B, ldb, A, lda, &beta, C, ldc));
}

// The same in FP32 (--mixed).
inline void gemm_rm(cublasHandle_t handle, bool trans_a, bool trans_b, int m, int n, int k, float alpha,
                    const float *A, int lda, const float *B, int ldb, float beta, float *C, int ldc)
{
    CUBLAS_CHECK(cublasSgemm(handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k,
                             &alpha, B, ldb, A, lda, &beta, C, ldc));
}

// The same for batch independent products with constant strides between the
// matrices of consecutive batch entries (a stride of 0 reuses one matrix).
inline void gemm_rm_batched(cublasHandle_t handle, bool trans_a, bool trans_b, int m, int n, int k, double alpha,
                            const double *A, int lda, long long stride_a, const double *B, int ldb, long long stride_b,
                            double beta, double *C, int ldc, long long stride_c, int batch)
{
    CUBLAS_CHECK(cublasDgemmStridedBatched(handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                                           trans_a ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha, B, ldb, stride_b, A,
                                           lda, stride_a, &beta, C, ldc, stride_c, batch));
}

#ifdef __CUDACC__
// Sum of v over the block, valid in thread 0. Every thread of the block must
// call it, and blockDim.x must be a multiple of 32.
__device__ inline double block_sum(double v)
{
    __shared__ double partial[32];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_down_sync(0xffffffff, v, offset);
    __syncthreads();  // partial[] may still be read by the previous call
    if (lane == 0)
        partial[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = (lane < (int)(blockDim.x / 32)) ? partial[lane] : 0.0;
        for (int offset = 16; offset > 0; offset /= 2)
            v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}
#endif

// int2c.cu
void metric_gpu(const DeviceData &gpu);   // d_metric = (P|Q)
void deriv2c_gpu(const DeviceData &gpu);  // d_grad += -2 sum gamma_PQ d(P|Q)
size_t int2c_local_bytes();               // largest stack frame per thread of its kernels

// int3c.cu: d_A3 = (mu nu|P) of a batch; d_grad += 4 sum Gamma^P_mu nu d(mu nu|P), Gamma^P_mu nu in d_A3.
void int3c_batch_gpu(const DeviceData &gpu, const AuxBatch &batch);
void deriv3c_batch_gpu(const DeviceData &gpu, const AuxBatch &batch);
size_t int3c_local_bytes();  // largest stack frame per thread of its kernels

// pt2.cu
void amplitudes_gpu(const DeviceData &gpu, double e_i);  // d_amp*, d_energy from d_V (or d_V32)
void convert_gpu(const double *d_in, size_t n, float *d_out);  // FP64 -> FP32
void convert_gpu(const float *d_in, size_t n, double *d_out);  // FP32 -> FP64
void swap_leading_axes_gpu(const double *d_in, int n0, int n1, int n2, double *d_out);  // [i0][i1][i2] -> [i1][i0][i2]
