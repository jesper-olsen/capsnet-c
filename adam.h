// Adam optimiser, formulated as in Keras (TF-style epsilon placement):
//   alpha = lr * sqrt(1 - b2^t) / (1 - b1^t)
//   m += (g - m) (1 - b1);  v += (g^2 - v) (1 - b2);  p -= alpha m / (sqrt(v) + eps)
// Defaults as in Keras: b1 = 0.9, b2 = 0.999, eps = 1e-7.

#ifndef ADAM_H
#define ADAM_H

#include <stddef.h>

#include "caps.h" // REAL

// A parameter tensor and its gradient (not owned).
typedef struct {
        REAL *p, *g;
        size_t n;
} Param;

typedef struct {
        int t;             // steps taken
        int n_params;
        const Param *params;
        REAL *m, *v;       // moments of all parameters, concatenated in params order
        size_t total;
} Adam;

// params must outlive the optimiser.
[[nodiscard]] bool adam_init(Adam *a, const Param *params, int n_params);
void adam_free(Adam *a);

// One update with learning rate lr from the gradients currently in params[i].g.
void adam_step(Adam *a, REAL lr);

#endif // ADAM_H
