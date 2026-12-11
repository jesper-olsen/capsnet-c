#include "conv.h"

#include <stdlib.h>
#include <string.h>

#include "gemm.h"

bool conv_init(Conv2D *c, int h, int w, int cin, int k, int stride, int cout, int n_max)
{
        *c = (Conv2D){};
        if (k < 1 || stride < 1 || h < k || w < k || cin < 1 || cout < 1 || n_max < 1)
                return false;
        int ho = (h - k) / stride + 1, wo = (w - k) / stride + 1;
        size_t kdim = (size_t)k * k * cin;
        *c = (Conv2D){.h = h, .w = w, .cin = cin, .k = k, .stride = stride, .cout = cout, .ho = ho, .wo = wo,
                      .n_max = n_max,
                      .W = calloc(kdim * cout, sizeof(REAL)), .b = calloc(cout, sizeof(REAL)),
                      .dW = calloc(kdim * cout, sizeof(REAL)), .db = calloc(cout, sizeof(REAL)),
                      .col = calloc((size_t)n_max * ho * wo * kdim, sizeof(REAL))};
        if (!c->W || !c->b || !c->dW || !c->db || !c->col) {
                conv_free(c);
                return false;
        }
        return true;
}

void conv_free(Conv2D *c)
{
        free(c->W);
        free(c->b);
        free(c->dW);
        free(c->db);
        free(c->col);
        *c = (Conv2D){};
}

void conv_zero_grad(Conv2D *c)
{
        memset(c->dW, 0, sizeof(REAL) * (size_t)c->k * c->k * c->cin * c->cout);
        memset(c->db, 0, sizeof(REAL) * c->cout);
}

// col row (s, oy, ox) holds the input patch under that output pixel, ordered
// (ky, kx, ci) like the kernel. One kernel row (k pixels x cin channels) is
// contiguous in x, so the patch is copied as k contiguous segments.
static void im2col(const Conv2D *c, const REAL *x, int n)
{
        const size_t seg = (size_t)c->k * c->cin;
        REAL *dst = c->col;
        for (int s = 0; s < n; s++)
                for (int oy = 0; oy < c->ho; oy++)
                        for (int ox = 0; ox < c->wo; ox++)
                                for (int ky = 0; ky < c->k; ky++) {
                                        const REAL *src =
                                            x + (((size_t)s * c->h + (size_t)oy * c->stride + ky) * c->w +
                                                 (size_t)ox * c->stride) * c->cin;
                                        memcpy(dst, src, seg * sizeof(REAL));
                                        dst += seg;
                                }
}

// Adjoint of im2col: adds every col row back into the pixels it was copied from.
static void col2im_add(const Conv2D *c, REAL *dx, int n)
{
        const size_t seg = (size_t)c->k * c->cin;
        const REAL *src = c->col;
        for (int s = 0; s < n; s++)
                for (int oy = 0; oy < c->ho; oy++)
                        for (int ox = 0; ox < c->wo; ox++)
                                for (int ky = 0; ky < c->k; ky++) {
                                        REAL *dst =
                                            dx + (((size_t)s * c->h + (size_t)oy * c->stride + ky) * c->w +
                                                  (size_t)ox * c->stride) * c->cin;
                                        for (size_t e = 0; e < seg; e++)
                                                dst[e] += src[e];
                                        src += seg;
                                }
}

void conv_forward(Conv2D *c, const REAL *x, REAL *y, int n)
{
        const size_t rows = (size_t)n * c->ho * c->wo;
        const int kdim = c->k * c->k * c->cin;
        im2col(c, x, n);
        for (size_t r = 0; r < rows; r++)
                memcpy(y + r * c->cout, c->b, sizeof(REAL) * c->cout);
        // y += col W: [rows][kdim] x [kdim][cout]
        caps_gemm(false, false, (int)rows, c->cout, kdim, c->col, kdim, c->W, c->cout, 1, y, c->cout);
}

void conv_backward(Conv2D *c, const REAL *dy, REAL *dx, int n)
{
        const size_t rows = (size_t)n * c->ho * c->wo;
        const int kdim = c->k * c->k * c->cin;

        for (size_t r = 0; r < rows; r++)
                for (int j = 0; j < c->cout; j++)
                        c->db[j] += dy[r * c->cout + j];

        // dW += col^T dy: [kdim][rows] x [rows][cout]
        caps_gemm(true, false, kdim, c->cout, (int)rows, c->col, kdim, dy, c->cout, 1, c->dW, c->cout);

        if (!dx)
                return;
        // dcol = dy W^T: [rows][cout] x [cout][kdim], overwriting col, then scatter back
        caps_gemm(false, true, (int)rows, kdim, c->cout, dy, c->cout, c->W, c->cout, 0, c->col, kdim);
        memset(dx, 0, sizeof(REAL) * n * c->h * c->w * c->cin);
        col2im_add(c, dx, n);
}

void relu_forward(const REAL *x, REAL *y, size_t n)
{
        for (size_t i = 0; i < n; i++)
                y[i] = x[i] > 0 ? x[i] : 0;
}

void relu_backward(const REAL *y, const REAL *dy, REAL *dx, size_t n)
{
        for (size_t i = 0; i < n; i++)
                dx[i] = y[i] > 0 ? dy[i] : 0;
}
