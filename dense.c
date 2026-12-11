#include "dense.h"

#include <stdlib.h>
#include <string.h>
#include <tgmath.h>

#include "gemm.h"

bool dense_init(Dense *d, int in, int out)
{
        *d = (Dense){.in = in, .out = out,
                     .W = calloc((size_t)in * out, sizeof(REAL)), .b = calloc(out, sizeof(REAL)),
                     .dW = calloc((size_t)in * out, sizeof(REAL)), .db = calloc(out, sizeof(REAL))};
        if (!d->W || !d->b || !d->dW || !d->db) {
                dense_free(d);
                return false;
        }
        return true;
}

void dense_free(Dense *d)
{
        free(d->W);
        free(d->b);
        free(d->dW);
        free(d->db);
        *d = (Dense){};
}

void dense_zero_grad(Dense *d)
{
        memset(d->dW, 0, sizeof(REAL) * (size_t)d->in * d->out);
        memset(d->db, 0, sizeof(REAL) * d->out);
}

void dense_forward(const Dense *d, const REAL *x, REAL *y, int n)
{
        for (int s = 0; s < n; s++)
                memcpy(y + (size_t)s * d->out, d->b, sizeof(REAL) * d->out);
        caps_gemm(false, false, n, d->out, d->in, x, d->in, d->W, d->out, 1, y, d->out);
}

void dense_backward(Dense *d, const REAL *x, const REAL *dy, REAL *dx, int n)
{
        for (int s = 0; s < n; s++)
                for (int j = 0; j < d->out; j++)
                        d->db[j] += dy[(size_t)s * d->out + j];
        // dW += x^T dy: [in][n] x [n][out]
        caps_gemm(true, false, d->in, d->out, n, x, d->in, dy, d->out, 1, d->dW, d->out);
        // dx = dy W^T: [n][out] x [out][in]
        if (dx)
                caps_gemm(false, true, n, d->in, d->out, dy, d->out, d->W, d->out, 0, dx, d->in);
}

void sigmoid_forward(const REAL *x, REAL *y, size_t n)
{
        for (size_t i = 0; i < n; i++)
                y[i] = 1 / (1 + exp(-x[i]));
}

void sigmoid_backward(const REAL *y, const REAL *dy, REAL *dx, size_t n)
{
        for (size_t i = 0; i < n; i++)
                dx[i] = dy[i] * y[i] * (1 - y[i]);
}
