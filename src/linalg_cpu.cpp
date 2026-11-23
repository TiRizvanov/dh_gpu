#include "linalg_cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef CPU_BLAS
#ifdef USE_MKL
#include <mkl.h>
#else
#include <cblas.h>
#include <lapacke.h>
#endif

// dh_cpu_blas: the same operations as BLAS and LAPACK calls on the same row-major arrays.
void gemm(bool trans_a, bool trans_b, int m, int n, int k, double alpha, const double *A, int lda, const double *B,
          int ldb, double beta, double *C, int ldc)
{
    cblas_dgemm(CblasRowMajor, trans_a ? CblasTrans : CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans, m, n, k,
                alpha, A, lda, B, ldb, beta, C, ldc);
}

void cholesky_lower(int n, double *A)
{
    const int info = LAPACKE_dpotrf(LAPACK_ROW_MAJOR, 'L', n, A, n);
    if (info != 0) {
        fprintf(stderr, "Error: the auxiliary metric is not positive definite (LAPACK info %d)\n", info);
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            A[(size_t)i * n + j] = 0.0;
}

// x <- L^-1 x for every row x of X is X <- X L^-T.
void solve_lower_rows(int n, const double *L, int nrows, double *X, int ldx)
{
    cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans, CblasNonUnit, nrows, n, 1.0, L, n, X, ldx);
}

// x <- L^-T x for every row x of X is X <- X L^-1.
void solve_lower_transpose_rows(int n, const double *L, int nrows, double *X, int ldx)
{
    cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasNoTrans, CblasNonUnit, nrows, n, 1.0, L, n, X, ldx);
}

#else

void gemm(bool trans_a, bool trans_b, int m, int n, int k, double alpha, const double *A, int lda, const double *B,
          int ldb, double beta, double *C, int ldc)
{
#pragma omp parallel
    {
        std::vector<double> a_row(k);
#pragma omp for schedule(static)
        for (int i = 0; i < m; ++i) {
            for (int l = 0; l < k; ++l)
                a_row[l] = trans_a ? A[(size_t)l * lda + i] : A[(size_t)i * lda + l];
            double *c = C + (size_t)i * ldc;
            if (trans_b) {
                // C[i][j] = sum_l a[l] B[j][l]: one dot product per entry, both contiguous.
                for (int j = 0; j < n; ++j) {
                    const double *b = B + (size_t)j * ldb;
                    double sum = 0.0;
                    for (int l = 0; l < k; ++l)
                        sum += a_row[l] * b[l];
                    c[j] = alpha * sum + (beta == 0.0 ? 0.0 : beta * c[j]);
                }
            } else {
                // C[i][:] += a[l] B[l][:]: rows of B in order, contiguous inner loop.
                for (int j = 0; j < n; ++j)
                    c[j] = (beta == 0.0) ? 0.0 : beta * c[j];
                for (int l = 0; l < k; ++l) {
                    const double s = alpha * a_row[l];
                    if (s == 0.0)
                        continue;
                    const double *b = B + (size_t)l * ldb;
                    for (int j = 0; j < n; ++j)
                        c[j] += s * b[j];
                }
            }
        }
    }
}

void cholesky_lower(int n, double *A)
{
    for (int j = 0; j < n; ++j) {
        double d = A[(size_t)j * n + j];
        for (int k = 0; k < j; ++k)
            d -= A[(size_t)j * n + k] * A[(size_t)j * n + k];
        if (!(d > 0.0)) {
            fprintf(stderr, "Error: the auxiliary metric is not positive definite (pivot %d)\n", j);
            exit(EXIT_FAILURE);
        }
        const double ljj = std::sqrt(d);
        A[(size_t)j * n + j] = ljj;
#pragma omp parallel for schedule(static)
        for (int i = j + 1; i < n; ++i) {
            double s = A[(size_t)i * n + j];
            for (int k = 0; k < j; ++k)
                s -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
            A[(size_t)i * n + j] = s / ljj;
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            A[(size_t)i * n + j] = 0.0;
}

void solve_lower_rows(int n, const double *L, int nrows, double *X, int ldx)
{
#pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        double *x = X + (size_t)r * ldx;
        for (int q = 0; q < n; ++q) {
            double s = x[q];
            const double *l = L + (size_t)q * n;
            for (int p = 0; p < q; ++p)
                s -= l[p] * x[p];
            x[q] = s / l[q];
        }
    }
}

void solve_lower_transpose_rows(int n, const double *L, int nrows, double *X, int ldx)
{
#pragma omp parallel for schedule(static)
    for (int r = 0; r < nrows; ++r) {
        double *x = X + (size_t)r * ldx;
        for (int p = n - 1; p >= 0; --p) {
            double s = x[p];
            for (int q = p + 1; q < n; ++q)
                s -= L[(size_t)q * n + p] * x[q];
            x[p] = s / L[(size_t)p * n + p];
        }
    }
}

#endif
