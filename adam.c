#include "adam.h"

#include <stdlib.h>
#include <tgmath.h>

#define BETA1 ((REAL)0.9)
#define BETA2 ((REAL)0.999)
//#define EPS   ((REAL)1e-7)
#define EPS   ((REAL)1e-8)

bool adam_init(Adam *a, const Param *params, int n_params)
{
        size_t total = 0;
        for (int i = 0; i < n_params; i++)
                total += params[i].n;
        *a = (Adam){.n_params = n_params, .params = params, .total = total,
                    .m = calloc(total ? total : 1, sizeof(REAL)), .v = calloc(total ? total : 1, sizeof(REAL))};
        if (!a->m || !a->v) {
                adam_free(a);
                return false;
        }
        return true;
}

void adam_free(Adam *a)
{
        free(a->m);
        free(a->v);
        *a = (Adam){};
}

void adam_step(Adam *a, REAL lr)
{
        a->t++;
        const REAL alpha = lr * sqrt(1 - pow(BETA2, a->t)) / (1 - pow(BETA1, a->t));
        REAL *m = a->m, *v = a->v;
        for (int i = 0; i < a->n_params; i++) {
                REAL *p = a->params[i].p;
                const REAL *g = a->params[i].g;
                for (size_t j = 0; j < a->params[i].n; j++, m++, v++) {
                        *m += (g[j] - *m) * (1 - BETA1);
                        *v += (g[j] * g[j] - *v) * (1 - BETA2);
                        p[j] -= alpha * *m / (sqrt(*v) + EPS);
                }
        }
}
