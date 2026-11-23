// Dense linear algebra for the CPU reference: plain row-major loops with
// OpenMP, the same operations the GPU driver hands to cuBLAS and cuSOLVER.
// Readable rather than fast; make dh_cpu_blas builds the same functions on
// BLAS and LAPACK (linalg_cpu.cpp, CPU_BLAS) for a fair CPU baseline.
#pragma once

// C = alpha op(A) op(B) + beta C for row-major matrices, op(A) m x k,
// op(B) k x n, C m x n, with leading dimensions (row lengths) lda, ldb, ldc.
void gemm(bool trans_a, bool trans_b, int m, int n, int k, double alpha, const double *A, int lda, const double *B,
          int ldb, double beta, double *C, int ldc);

// In-place Cholesky factorization of a symmetric positive definite n x n
// matrix: on return the lower triangle holds L with A = L L^T and the upper
// triangle is zero. Exits with an error if A is not positive definite.
void cholesky_lower(int n, double *A);

// For each of the nrows rows x of X (row length ldx): x <- L^-1 x.
void solve_lower_rows(int n, const double *L, int nrows, double *X, int ldx);

// For each of the nrows rows x of X: x <- L^-T x.
void solve_lower_transpose_rows(int n, const double *L, int nrows, double *X, int ldx);
