// 2-D convolution (valid padding, square kernel) via im2col + GEMM, and ReLU. C23.
//
// Layouts follow Keras (channels_last):
//   activations  x: [n][h][w][cin]       y: [n][ho][wo][cout]
//   kernel       W: [k][k][cin][cout]    i.e. a [k*k*cin][cout] matrix
// so Keras weights can be copied in as they are. The conv layer of CapsNet's
// primary capsules needs no reshape: y viewed as [n][ho*wo*cout/d][d] is the
// capsule array, ready for caps_squash.

#ifndef CONV_H
#define CONV_H

#include <stddef.h>

#include "caps.h" // REAL

typedef struct {
        int h, w, cin;       // input
        int k, stride, cout; // kernel size, stride, output channels
        int ho, wo;          // output size, (h - k) / stride + 1, (w - k) / stride + 1
        int n_max;           // most samples per forward/backward call
        REAL *W, *b;         // [k*k*cin][cout], [cout]
        REAL *dW, *db;       // gradients; conv_backward accumulates into them
        REAL *col;           // im2col buffer [n_max*ho*wo][k*k*cin]
} Conv2D;

// W, b and their gradients are zero-initialised; the caller fills W and b.
// Returns false on out of memory or if the kernel does not fit the input.
[[nodiscard]] bool conv_init(Conv2D *c, int h, int w, int cin, int k, int stride, int cout, int n_max);
void conv_free(Conv2D *c);
void conv_zero_grad(Conv2D *c);

// x is [n][h][w][cin], y is [n][ho][wo][cout], n <= n_max.
void conv_forward(Conv2D *c, const REAL *x, REAL *y, int n);

// dy is [n][ho][wo][cout]. Adds to c->dW and c->db. If dx is not null it is
// overwritten with d(loss)/d(x), [n][h][w][cin]; pass null for the first layer.
// Must directly follow conv_forward on the same x: the im2col buffer is reused
// (and overwritten when dx is requested).
void conv_backward(Conv2D *c, const REAL *dy, REAL *dx, int n);

// y = max(x, 0). x == y is allowed.
void relu_forward(const REAL *x, REAL *y, size_t n);

// dx = dy where the ReLU output y was positive, else 0. dx == dy is allowed.
void relu_backward(const REAL *y, const REAL *dy, REAL *dx, size_t n);

#endif // CONV_H
