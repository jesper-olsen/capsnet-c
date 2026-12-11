// Fully connected layer and sigmoid. Layout as Keras Dense: W is [in][out].

#ifndef DENSE_H
#define DENSE_H

#include <stddef.h>

#include "caps.h" // REAL

typedef struct {
        int in, out;
        REAL *W, *b;   // [in][out], [out]
        REAL *dW, *db; // gradients; dense_backward accumulates into them
} Dense;

// W, b and gradients are zero-initialised; the caller fills W (and b).
[[nodiscard]] bool dense_init(Dense *d, int in, int out);
void dense_free(Dense *d);
void dense_zero_grad(Dense *d);

// x is [n][in], y is [n][out]: y = x W + b.
void dense_forward(const Dense *d, const REAL *x, REAL *y, int n);

// dy is [n][out]; x is the input given to dense_forward. Adds to dW, db. If dx
// is not null it is overwritten with d(loss)/d(x), [n][in].
void dense_backward(Dense *d, const REAL *x, const REAL *dy, REAL *dx, int n);

// y = 1 / (1 + exp(-x)). x == y is allowed.
void sigmoid_forward(const REAL *x, REAL *y, size_t n);

// dx = dy y (1 - y), y the sigmoid output. dx == dy is allowed.
void sigmoid_backward(const REAL *y, const REAL *dy, REAL *dx, size_t n);

#endif // DENSE_H
