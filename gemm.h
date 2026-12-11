// Row-major GEMM for REAL: C = op(A) op(B) + beta C, op(X) = X or X^T.
//
// Plain C fallback by default (for the gradient checks; far too slow for training).
// Build with -DCAPS_BLAS for cblas_sgemm / cblas_dgemm: Accelerate on macOS
// (add -framework Accelerate), <cblas.h> elsewhere.

#ifndef GEMM_H
#define GEMM_H

#include <stddef.h>

#include "caps.h" // REAL

#ifdef CAPS_BLAS
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
#endif
#endif

// A is m x k (k x m if ta), B is k x n (n x k if tb), C is m x n; lda, ldb, ldc are row strides.
static inline void caps_gemm(bool ta, bool tb, int m, int n, int k, const REAL *a, int lda, const REAL *b, int ldb,
                             REAL beta, REAL *c, int ldc)
{
#ifdef CAPS_BLAS
        _Generic((REAL)0, float: cblas_sgemm, double: cblas_dgemm)(
            CblasRowMajor, ta ? CblasTrans : CblasNoTrans, tb ? CblasTrans : CblasNoTrans, m, n, k, 1, a, lda, b, ldb,
            beta, c, ldc);
#else
        for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                        c[(size_t)i * ldc + j] = beta == 0 ? 0 : beta * c[(size_t)i * ldc + j];
        for (int i = 0; i < m; i++)
                for (int p = 0; p < k; p++) {
                        REAL x = ta ? a[(size_t)p * lda + i] : a[(size_t)i * lda + p];
                        for (int j = 0; j < n; j++)
                                c[(size_t)i * ldc + j] += x * (tb ? b[(size_t)j * ldb + p] : b[(size_t)p * ldb + j]);
                }
#endif
}

#endif // GEMM_H
