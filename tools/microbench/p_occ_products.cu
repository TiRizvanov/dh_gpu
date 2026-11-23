// cuBLAS micro-benchmark behind log.txt v2: forms of the P_occ product of one
// pair-loop iteration at water16 sizes (nact 64, nvir 320).
//   P_occ[j][l] += sum_{a,b} Tt[a][j][b] t[a][l][b]
// Build and run on a V100 node:
//   nvcc -O3 -arch=sm_70 tools/microbench/p_occ_products.cu -lcublas -o p_occ_products
//   srun --partition=v100 --gres=gpu:1 ./p_occ_products
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cublas_v2.h>

#define CK(x) do { auto e = (x); if (e != 0) { printf("error %d at line %d\n", (int)e, __LINE__); exit(1); } } while (0)

static void gemm_rm(cublasHandle_t h, bool ta, bool tb, int m, int n, int k, double alpha, const double *A, int lda,
                    const double *B, int ldb, double beta, double *C, int ldc)
{
    CK(cublasDgemm(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha, B, ldb, A, lda,
                   &beta, C, ldc));
}
static void gemm_rm_batched(cublasHandle_t h, bool ta, bool tb, int m, int n, int k, double alpha, const double *A,
                            int lda, long long sa, const double *B, int ldb, long long sb, double beta, double *C,
                            int ldc, long long sc, int batch)
{
    CK(cublasDgemmStridedBatched(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &alpha, B,
                                 ldb, sb, A, lda, sa, &beta, C, ldc, sc, batch));
}

template <typename F>
static float time_ms(F f, int reps)
{
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    f();
    cudaEventRecord(a);
    for (int r = 0; r < reps; ++r)
        f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    return ms / reps;
}

int main()
{
    const int nact = 64, nvir = 320, NI = 4;
    const size_t block = (size_t)nvir * nact * nvir;
    std::vector<double> h(block * NI);
    for (auto &x : h)
        x = rand() / (double)RAND_MAX - 0.5;
    double *amp, *amp_t, *W, *P, *ones;
    CK(cudaMalloc(&amp, block * NI * 8));
    CK(cudaMalloc(&amp_t, block * NI * 8));
    CK(cudaMalloc(&W, (size_t)nvir * nact * nact * NI * 8));
    CK(cudaMalloc(&P, (size_t)nvir * nvir * 8));
    CK(cudaMalloc(&ones, nvir * NI * 8));
    cudaMemcpy(amp, h.data(), block * NI * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(amp_t, h.data(), block * NI * 8, cudaMemcpyHostToDevice);
    std::vector<double> h1(nvir * NI, 1.0);
    cudaMemcpy(ones, h1.data(), nvir * NI * 8, cudaMemcpyHostToDevice);
    cudaMemset(W, 0, (size_t)nvir * nact * nact * NI * 8);
    cublasHandle_t hd;
    CK(cublasCreate(&hd));
    const double gf = 2.0 * nact * nact * (double)nvir * nvir / 1e9;

    // Current: one product over k = (a, b) of the [j][a][b] copies (same sizes; contents do not matter).
    float t0 = time_ms([&] { gemm_rm(hd, false, true, nact, nact, nvir * nvir, -2.0, amp_t, nvir * nvir, amp,
                                     nvir * nvir, 1.0, P, nact); }, 20);
    // Batched over a, one 64 x 64 x 320 product per a into W[a].
    float t1 = time_ms([&] { gemm_rm_batched(hd, false, true, nact, nact, nvir, 1.0, amp_t, nvir, (long long)nact * nvir,
                                             amp, nvir, (long long)nact * nvir, 1.0, W, nact, (long long)nact * nact,
                                             nvir); }, 20);
    // Batched over a for NI occupied orbitals at once (NI * nvir entries), per i.
    float t2 = time_ms([&] { gemm_rm_batched(hd, false, true, nact, nact, nvir, 1.0, amp_t, nvir, (long long)nact * nvir,
                                             amp, nvir, (long long)nact * nvir, 1.0, W, nact, (long long)nact * nact,
                                             nvir * NI); }, 20) / NI;
    // Final reduction P = -2 sum_a W[a]: one GEMV per build.
    const double m2 = -2.0, zero = 0.0;
    float t3 = time_ms([&] { CK(cublasDgemv(hd, CUBLAS_OP_N, nact * nact, nvir, &m2, W, nact * nact, ones, 1, &zero, P,
                                            1)); }, 20);
    // P_vir for comparison: 320 x 320 x 20480.
    float t4 = time_ms([&] { gemm_rm(hd, false, true, nvir, nvir, nact * nvir, 2.0, amp_t, nact * nvir, amp,
                                     nact * nvir, 1.0, P, nvir); }, 20);
    printf("current single product   %.3f ms  %.2f TFLOP/s\n", t0, gf / t0);
    printf("batched over a           %.3f ms  %.2f TFLOP/s\n", t1, gf / t1);
    printf("batched over a, %d i     %.3f ms  %.2f TFLOP/s (per i)\n", NI, t2, gf / t2);
    printf("final gemv               %.3f ms\n", t3);
    printf("P_vir product            %.3f ms  %.2f TFLOP/s\n", t4, 2.0 * nvir * nvir * (double)nact * nvir / 1e9 / t4);
    return 0;
}
