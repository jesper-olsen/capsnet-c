// Capsule network core (C23): squash, routing-by-agreement layer, margin loss.
//
// Sabour, Frosst, Hinton: "Dynamic Routing Between Capsules" (NIPS 2017).
// Maths and memory layout follow XifengGuo/CapsNet-Keras (branch tf2.2):
//   - squash uses eps = 1e-7 (Keras K.epsilon()) inside the sqrt
//   - routing logits start at zero, softmax runs over the OUTPUT capsules
//   - the gradient flows through all routing iterations (no stop-gradient)
//   - W is [n_out][n_in][d_out][d_in], u_hat[j][i] = W[j][i] * u[i]
//
// All functions work on a single sample. REAL is the scalar type; build with
// -DREAL=double for gradient checks.

#ifndef CAPS_H
#define CAPS_H

#include <stddef.h>

#ifndef REAL
#define REAL float
#endif

#define CAPS_EPS      ((REAL)1e-7)
#define CAPS_M_PLUS   ((REAL)0.9)
#define CAPS_M_MINUS  ((REAL)0.1)
#define CAPS_LAMBDA   ((REAL)0.5)

// v[k] = |s[k]|^2 / (1 + |s[k]|^2) * s[k] / |s[k]|, for n_vec vectors of length dim.
void caps_squash(const REAL *s, REAL *v, int n_vec, int dim);

// ds = d(loss)/d(s) given dv = d(loss)/d(v). s is the squash input.
void caps_squash_backward(const REAL *s, const REAL *dv, REAL *ds, int n_vec, int dim);

// Margin loss of one sample: v is [n_class][dim], label is the true class.
// Returns the loss summed over classes. If dv is not null it receives
// d(loss)/d(v), [n_class][dim]. Length of a capsule is sqrt(|v|^2 + eps).
REAL caps_margin_loss(const REAL *v, int n_class, int dim, int label, REAL *dv);

typedef struct {
        int n_in, d_in;   // n_in input capsules of d_in dimensions
        int n_out, d_out; // n_out output capsules of d_out dimensions
        int routings;     // routing iterations, >= 1
        REAL *W;          // [n_out][n_in][d_out][d_in]
        REAL *dW;         // same shape; caps_layer_backward accumulates into it
} CapsLayer;

// Per-sample forward state, scratch space for the backward pass included.
typedef struct {
        REAL *u_hat; // [n_out][n_in][d_out]
        REAL *c;     // [routings][n_out][n_in]   coupling coefficients
        REAL *s;     // [routings][n_out][d_out]  pre-squash
        REAL *v;     // [routings][n_out][d_out]  post-squash; the output is the last one
        REAL *mem;   // owns all of the above and the backward scratch
        REAL *b, *du_hat, *db, *dc, *dv_tot, *ds; // scratch
} CapsCache;

// W and dW are zero-initialised; the caller fills W. Returns false on out of memory.
[[nodiscard]] bool caps_layer_init(CapsLayer *l, int n_in, int d_in, int n_out, int d_out, int routings);
void caps_layer_free(CapsLayer *l);
void caps_layer_zero_grad(CapsLayer *l);

[[nodiscard]] bool caps_cache_init(CapsCache *k, const CapsLayer *l);
void caps_cache_free(CapsCache *k);

// u is [n_in][d_in].
void caps_layer_forward(const CapsLayer *l, const REAL *u, CapsCache *k);

// The layer output of the last forward pass: [n_out][d_out].
static inline const REAL *caps_output(const CapsLayer *l, const CapsCache *k)
{
        return k->v + (size_t)(l->routings - 1) * l->n_out * l->d_out;
}

// dv = d(loss)/d(output), [n_out][d_out]. Adds to l->dW and overwrites du,
// the gradient w.r.t. the input u, [n_in][d_in]. k must come from the
// matching caps_layer_forward(l, u, k).
void caps_layer_backward(CapsLayer *l, const REAL *u, CapsCache *k, const REAL *dv, REAL *du);

#endif // CAPS_H
