// cuBLAS micro-benchmark: B = L^-1 X for the water16 sizes of steps 3 and 5
// (naux 1360, nocc * nvir 25600 right-hand sides), as a triangular solve
// (cublasDtrsm) or as a product with an explicit L^-1 (cublasDtrmm out of
// place and in place, or cublasDgemm with the full matrix). L is the Cholesky factor of a
// well-conditioned test matrix; only the time is compared.
// Build and run on a V100 node:
//   nvcc -O3 -arch=sm_70 tools/microbench/triangular_solves.cu -lcublas -o triangular_solves
//   srun --partition=v100 --gres=gpu:1 ./triangular_solves
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cublas_v2.h>

#define CK(x) do { auto e = (x); if (e != 0) { printf("error %d at line %d\n", (int)e, __LINE__); exit(1); } } while (0)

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
    const int n = 1360, nrhs = 25600;
    // Column-major lower-triangular L with a dominant diagonal.
    std::vector<double> h_L((size_t)n * n, 0.0);
    for (int j = 0; j < n; ++j)
        for (int i = j; i < n; ++i)
            h_L[(size_t)j * n + i] = (i == j) ? 2.0 : 0.5 * (rand() / (double)RAND_MAX - 0.5) / n;
    std::vector<double> h_X((size_t)n * nrhs);
    for (auto &x : h_X)
        x = rand() / (double)RAND_MAX - 0.5;
    double *L, *X, *Y;
    CK(cudaMalloc(&L, h_L.size() * 8));
    CK(cudaMalloc(&X, h_X.size() * 8));
    CK(cudaMalloc(&Y, h_X.size() * 8));
    cudaMemcpy(L, h_L.data(), h_L.size() * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(X, h_X.data(), h_X.size() * 8, cudaMemcpyHostToDevice);
    cublasHandle_t h;
    CK(cublasCreate(&h));
    const double one = 1.0, zero = 0.0;
    const double gf_tri = (double)n * n * nrhs / 1e9;  // triangular: n^2 nrhs flops
    float t_trsm = time_ms([&] {
        cudaMemcpy(Y, X, h_X.size() * 8, cudaMemcpyDeviceToDevice);
        CK(cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, L,
                       n, Y, n));
    }, 5);
    float t_copy = time_ms([&] { cudaMemcpy(Y, X, h_X.size() * 8, cudaMemcpyDeviceToDevice); }, 5);
    // The explicit inverse would be computed once per build; here L itself stands in for it.
    float t_trmm = time_ms([&] {
        CK(cublasDtrmm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, L,
                       n, X, n, Y, n));
    }, 5);
    float t_trmm_in_place = time_ms([&] {
        cudaMemcpy(Y, X, h_X.size() * 8, cudaMemcpyDeviceToDevice);
        CK(cublasDtrmm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, n, nrhs, &one, L,
                       n, Y, n, Y, n));
    }, 5);
    float t_gemm = time_ms([&] {
        CK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, nrhs, n, &one, L, n, X, n, &zero, Y, n));
    }, 5);
    printf("trsm %.3f ms (%.2f TFLOP/s, copy excluded)\n", t_trsm - t_copy, gf_tri / (t_trsm - t_copy));
    printf("trmm %.3f ms (%.2f TFLOP/s)\n", t_trmm, gf_tri / t_trmm);
    printf("trmm in place %.3f ms (%.2f TFLOP/s, copy excluded)\n", t_trmm_in_place - t_copy,
           gf_tri / (t_trmm_in_place - t_copy));
    printf("gemm %.3f ms (%.2f TFLOP/s on 2x the flops)\n", t_gemm, 2.0 * gf_tri / t_gemm);
    return 0;
}
