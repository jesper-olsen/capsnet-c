// Gradient checks for the capsule core: analytic gradients vs central differences.
//
//   cc -std=c23 -O2 -DREAL=double caps.c caps_check.c -lm -o caps_check && ./caps_check

#include "caps.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(sizeof(REAL) == sizeof(double), "build with -DREAL=double");

#define H   1e-6
#define TOL 1e-6

static uint64_t rng_state = 0x9e3779b97f4a7c15u;

// uniform in [-1, 1)
static REAL rnd(void)
{
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        return (REAL)((double)(rng_state >> 11) / 4503599627370496.0 - 1.0);
}

static void fill(REAL *x, size_t n, REAL scale)
{
        for (size_t i = 0; i < n; i++)
                x[i] = scale * rnd();
}

// Norm-wise comparison: max |analytic - numeric| over max |analytic|. A per-entry
// relative error is dominated by finite-difference roundoff on tiny entries.
typedef struct {
        double max_diff, max_ref;
} Cmp;

static void cmp_add(Cmp *c, double analytic, double numeric)
{
        c->max_diff = fmax(c->max_diff, fabs(analytic - numeric));
        c->max_ref = fmax(c->max_ref, fabs(analytic));
}

static double cmp_err(const Cmp *c)
{
        return c->max_diff / fmax(c->max_ref, 1e-12);
}

static int report(const char *name, double err)
{
        int bad = err > TOL;
        printf("%-34s norm-wise err %.3e  %s\n", name, err, bad ? "FAIL" : "ok");
        return bad;
}

// ---- squash ---------------------------------------------------------------

static REAL squash_obj(const REAL *s, const REAL *probe, int n_vec, int dim)
{
        REAL v[3 * 4];
        caps_squash(s, v, n_vec, dim);
        REAL f = 0;
        for (int i = 0; i < n_vec * dim; i++)
                f += probe[i] * v[i];
        return f;
}

static int check_squash(void)
{
        enum { N = 3, D = 4 };
        REAL s[N * D], probe[N * D], ds[N * D];
        fill(s, N * D, 1.5);
        fill(probe, N * D, 1);
        caps_squash_backward(s, probe, ds, N, D);

        Cmp c = {};
        for (int i = 0; i < N * D; i++) {
                REAL x = s[i];
                s[i] = x + H;
                REAL fp = squash_obj(s, probe, N, D);
                s[i] = x - H;
                REAL fm = squash_obj(s, probe, N, D);
                s[i] = x;
                cmp_add(&c, ds[i], (fp - fm) / (2 * H));
        }
        return report("squash backward", cmp_err(&c));
}

// ---- margin loss ----------------------------------------------------------

static int check_margin(void)
{
        enum { C = 5, D = 6 };
        REAL v[C * D], dv[C * D];
        int bad = 0;
        for (int label = 0; label < C; label++) {
                fill(v, C * D, 0.5); // lengths land on both sides of 0.1 and 0.9
                caps_margin_loss(v, C, D, label, dv);
                Cmp c = {};
                for (int i = 0; i < C * D; i++) {
                        REAL x = v[i];
                        v[i] = x + H;
                        REAL lp = caps_margin_loss(v, C, D, label, nullptr);
                        v[i] = x - H;
                        REAL lm = caps_margin_loss(v, C, D, label, nullptr);
                        v[i] = x;
                        cmp_add(&c, dv[i], (lp - lm) / (2 * H));
                }
                char name[64];
                snprintf(name, sizeof name, "margin loss backward (label %d)", label);
                bad |= report(name, cmp_err(&c));
        }
        return bad;
}

// ---- routing layer --------------------------------------------------------

// Scalar objective: sum(probe * output) if probe, else the margin loss for `label`.
static REAL layer_obj(const CapsLayer *l, CapsCache *k, const REAL *u, const REAL *probe, int label, REAL *dv)
{
        caps_layer_forward(l, u, k);
        const REAL *v = caps_output(l, k);
        size_t n = (size_t)l->n_out * l->d_out;
        if (probe) {
                REAL f = 0;
                for (size_t i = 0; i < n; i++)
                        f += probe[i] * v[i];
                if (dv)
                        memcpy(dv, probe, n * sizeof(REAL));
                return f;
        }
        return caps_margin_loss(v, l->n_out, l->d_out, label, dv);
}

static int check_layer(int routings, bool use_loss)
{
        enum { NI = 5, DI = 3, NJ = 4, DO = 6 };
        CapsLayer l;
        CapsCache k;
        if (!caps_layer_init(&l, NI, DI, NJ, DO, routings) || !caps_cache_init(&k, &l)) {
                fprintf(stderr, "out of memory\n");
                exit(1);
        }
        size_t nw = (size_t)NJ * NI * DO * DI;
        REAL u[NI * DI], du[NI * DI], probe[NJ * DO], dv[NJ * DO];
        fill(l.W, nw, 0.7);
        fill(u, NI * DI, 1);
        fill(probe, NJ * DO, 1);
        int label = 2;

        REAL *p = use_loss ? nullptr : probe;
        layer_obj(&l, &k, u, p, label, dv);
        caps_layer_zero_grad(&l);
        caps_layer_backward(&l, u, &k, dv, du);

        Cmp cu = {}, cw = {};
        for (int i = 0; i < NI * DI; i++) {
                REAL x = u[i];
                u[i] = x + H;
                REAL fp = layer_obj(&l, &k, u, p, label, nullptr);
                u[i] = x - H;
                REAL fm = layer_obj(&l, &k, u, p, label, nullptr);
                u[i] = x;
                cmp_add(&cu, du[i], (fp - fm) / (2 * H));
        }
        for (size_t i = 0; i < nw; i++) {
                REAL x = l.W[i];
                l.W[i] = x + H;
                REAL fp = layer_obj(&l, &k, u, p, label, nullptr);
                l.W[i] = x - H;
                REAL fm = layer_obj(&l, &k, u, p, label, nullptr);
                l.W[i] = x;
                cmp_add(&cw, l.dW[i], (fp - fm) / (2 * H));
        }
        caps_cache_free(&k);
        caps_layer_free(&l);

        char name[64];
        snprintf(name, sizeof name, "layer du, routings=%d, %s", routings, use_loss ? "margin loss" : "probe");
        int bad = report(name, cmp_err(&cu));
        snprintf(name, sizeof name, "layer dW, routings=%d, %s", routings, use_loss ? "margin loss" : "probe");
        return bad | report(name, cmp_err(&cw));
}

int main(void)
{
        int bad = check_squash();
        bad |= check_margin();
        for (int r = 1; r <= 3; r++) {
                bad |= check_layer(r, false);
                bad |= check_layer(r, true);
        }
        puts(bad ? "FAILED" : "all checks passed");
        return bad;
}
