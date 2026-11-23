// cuBLAS micro-benchmark: the V, Gh and P_vir products of the pair loop at
// water16 sizes for blocks of ni occupied orbitals per product (ni = 1, 2, 4),
// timed per orbital. Result on a V100: blocking gains 2 to 4 percent on V and
// Gh and makes the batched P_vir 2.5x slower, so dh_gpu keeps one i per product.
// Build and run on a V100 node:
//   nvcc -O3 -arch=sm_70 tools/microbench/pair_loop_blocks.cu -lcublas -o pair_loop_blocks
//   srun --partition=v100 --gres=gpu:1 ./pair_loop_blocks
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
    const int nact = 64, nvir = 320, naux = 1360, NIMAX = 4;
    const size_t block = (size_t)nvir * nact * nvir;
    double *B, *V, *amp, *Gh, *Pv;
    CK(cudaMalloc(&B, (size_t)nact * nvir * naux * 8));
    CK(cudaMalloc(&V, block * NIMAX * 8));
    CK(cudaMalloc(&amp, block * NIMAX * 8));
    CK(cudaMalloc(&Gh, (size_t)nact * nvir * naux * 8));
    CK(cudaMalloc(&Pv, (size_t)nvir * nvir * NIMAX * 8));
    std::vector<double> h((size_t)nact * nvir * naux);
    for (auto &x : h)
        x = rand() / (double)RAND_MAX - 0.5;
    cudaMemcpy(B, h.data(), h.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(V, h.data(), block * NIMAX * 8 < h.size() * 8 ? block * NIMAX * 8 : h.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(amp, h.data(), block * NIMAX * 8 < h.size() * 8 ? block * NIMAX * 8 : h.size() * 8, cudaMemcpyHostToDevice);
    cublasHandle_t hd;
    CK(cublasCreate(&hd));
    const double gf_v = 2.0 * nvir * (double)nact * nvir * naux / 1e9;
    const double gf_p = 2.0 * nvir * (double)nvir * nact * nvir / 1e9;
    for (int ni = 1; ni <= NIMAX; ni *= 2) {
        // V[(i a)][(j b)] = B[(i a)] B_act^T
        float tv = time_ms([&] { gemm_rm(hd, false, true, ni * nvir, nact * nvir, naux, 1.0, B, naux, B, naux, 0.0, V,
                                         nact * nvir); }, 10) / ni;
        // Gh[(i a)][Q] = Tt[(i a)][(j b)] B_act[(j b)][Q]
        float tg = time_ms([&] { gemm_rm(hd, false, false, ni * nvir, naux, nact * nvir, 1.0, amp, nact * nvir, B,
                                         naux, 0.0, Gh, naux); }, 10) / ni;
        // P_vir: one product per i into its own partial sum
        float tp = time_ms([&] { gemm_rm_batched(hd, false, true, nvir, nvir, nact * nvir, 2.0, amp, nact * nvir,
                                                 (long long)block, V, nact * nvir, (long long)block, 1.0, Pv, nvir,
                                                 (long long)nvir * nvir, ni); }, 10) / ni;
        printf("ni %d: V %.3f ms %.2f TF/s | Gh %.3f ms %.2f TF/s | P_vir %.3f ms %.2f TF/s (per i)\n", ni, tv,
               gf_v / tv, tg, gf_v / tg, tp, gf_p / tp);
    }
    return 0;
}
