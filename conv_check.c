// Gradient checks for conv.c: analytic gradients vs central differences.
//
//   cc -std=c23 -O2 -DREAL=double caps.c conv.c conv_check.c -lm -o conv_check && ./conv_check
// With BLAS (macOS): add -DCAPS_BLAS -framework Accelerate.

#include "conv.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static_assert(sizeof(REAL) == sizeof(double), "build with -DREAL=double");

#define H   1e-6
#define TOL 1e-6

static uint64_t rng_state = 0x2545f4914f6cdd1du;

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

// Norm-wise comparison: max |analytic - numeric| over max |analytic|.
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

static int report(const char *name, double err, double tol)
{
        int bad = !(err <= tol);
        printf("%-40s norm-wise err %.3e  %s\n", name, err, bad ? "FAIL" : "ok");
        return bad;
}

static double dot(const REAL *a, const REAL *b, size_t n)
{
        double s = 0;
        for (size_t i = 0; i < n; i++)
                s += a[i] * b[i];
        return s;
}

// Central difference of f() w.r.t. each entry of p[0..n), compared with g[0..n).
static double fd_check(REAL *p, const REAL *g, size_t n, double (*f)(void *), void *ctx)
{
        Cmp c = {};
        for (size_t i = 0; i < n; i++) {
                REAL x = p[i];
                p[i] = x + H;
                double fp = f(ctx);
                p[i] = x - H;
                double fm = f(ctx);
                p[i] = x;
                cmp_add(&c, g[i], (fp - fm) / (2 * H));
        }
        return cmp_err(&c);
}

// ---- single conv layer ------------------------------------------------------

typedef struct {
        Conv2D c;
        int n;
        REAL *x, *y, *probe;
} ConvCtx;

static double conv_obj(void *p)
{
        ConvCtx *t = p;
        conv_forward(&t->c, t->x, t->y, t->n);
        return dot(t->probe, t->y, (size_t)t->n * t->c.ho * t->c.wo * t->c.cout);
}

static int check_conv(int stride)
{
        enum { N = 2, Hh = 7, Ww = 8, Cin = 2, K = 3, Cout = 3 };
        ConvCtx t = {.n = N};
        if (!conv_init(&t.c, Hh, Ww, Cin, K, stride, Cout, N)) {
                fprintf(stderr, "conv_init failed\n");
                exit(1);
        }
        size_t nx = (size_t)N * Hh * Ww * Cin, ny = (size_t)N * t.c.ho * t.c.wo * Cout;
        size_t nw = (size_t)K * K * Cin * Cout;
        t.x = malloc(nx * sizeof(REAL));
        t.y = malloc(ny * sizeof(REAL));
        t.probe = malloc(ny * sizeof(REAL));
        REAL *dx = malloc(nx * sizeof(REAL));
        fill(t.x, nx, 1);
        fill(t.probe, ny, 1);
        fill(t.c.W, nw, 0.5);
        fill(t.c.b, Cout, 0.5);

        conv_forward(&t.c, t.x, t.y, N);
        conv_zero_grad(&t.c);
        conv_backward(&t.c, t.probe, dx, N);

        char name[64];
        int bad = 0;
        snprintf(name, sizeof name, "conv stride %d: dx", stride);
        bad |= report(name, fd_check(t.x, dx, nx, conv_obj, &t), TOL);
        snprintf(name, sizeof name, "conv stride %d: dW", stride);
        bad |= report(name, fd_check(t.c.W, t.c.dW, nw, conv_obj, &t), TOL);
        snprintf(name, sizeof name, "conv stride %d: db", stride);
        bad |= report(name, fd_check(t.c.b, t.c.db, Cout, conv_obj, &t), TOL);

        // dx == null must leave dW, db unchanged; two n=1 calls must add up to one n=2 call.
        REAL *dW = malloc(nw * sizeof(REAL)), *db = malloc(Cout * sizeof(REAL));
        memcpy(dW, t.c.dW, nw * sizeof(REAL));
        memcpy(db, t.c.db, Cout * sizeof(REAL));

        conv_forward(&t.c, t.x, t.y, N);
        conv_zero_grad(&t.c);
        conv_backward(&t.c, t.probe, nullptr, N);
        Cmp c1 = {};
        for (size_t i = 0; i < nw; i++)
                cmp_add(&c1, dW[i], t.c.dW[i]);
        for (int i = 0; i < Cout; i++)
                cmp_add(&c1, db[i], t.c.db[i]);
        snprintf(name, sizeof name, "conv stride %d: dx=null", stride);
        bad |= report(name, cmp_err(&c1), 1e-14);

        conv_zero_grad(&t.c);
        for (int s = 0; s < N; s++) {
                size_t xo = (size_t)s * Hh * Ww * Cin, yo = (size_t)s * t.c.ho * t.c.wo * Cout;
                conv_forward(&t.c, t.x + xo, t.y + yo, 1);
                conv_backward(&t.c, t.probe + yo, nullptr, 1);
        }
        Cmp c2 = {};
        for (size_t i = 0; i < nw; i++)
                cmp_add(&c2, dW[i], t.c.dW[i]);
        for (int i = 0; i < Cout; i++)
                cmp_add(&c2, db[i], t.c.db[i]);
        snprintf(name, sizeof name, "conv stride %d: chunked accumulate", stride);
        bad |= report(name, cmp_err(&c2), 1e-12);

        free(t.x); free(t.y); free(t.probe); free(dx); free(dW); free(db);
        conv_free(&t.c);
        return bad;
}

// ---- CapsNet front end: conv -> ReLU -> conv -> squash --------------------------

typedef struct {
        Conv2D c1, c2;
        int n, caps_dim;
        REAL *x, *a1, *r1, *a2, *v, *probe;
} Front;

static double front_obj(void *p)
{
        Front *t = p;
        conv_forward(&t->c1, t->x, t->a1, t->n);
        relu_forward(t->a1, t->r1, (size_t)t->n * t->c1.ho * t->c1.wo * t->c1.cout);
        conv_forward(&t->c2, t->r1, t->a2, t->n);
        size_t n2 = (size_t)t->n * t->c2.ho * t->c2.wo * t->c2.cout;
        caps_squash(t->a2, t->v, (int)(n2 / t->caps_dim), t->caps_dim);
        return dot(t->probe, t->v, n2);
}

static int check_front(void)
{
        enum { N = 2, S = 10, CAPS_DIM = 4 };
        Front t = {.n = N, .caps_dim = CAPS_DIM};
        if (!conv_init(&t.c1, S, S, 1, 3, 1, 5, N) || !conv_init(&t.c2, t.c1.ho, t.c1.wo, 5, 3, 2, 8, N)) {
                fprintf(stderr, "conv_init failed\n");
                exit(1);
        }
        size_t nx = (size_t)N * S * S, n1 = (size_t)N * t.c1.ho * t.c1.wo * 5,
               n2 = (size_t)N * t.c2.ho * t.c2.wo * 8;
        size_t nw1 = 3 * 3 * 1 * 5, nw2 = 3 * 3 * 5 * 8;
        t.x = malloc(nx * sizeof(REAL));
        t.a1 = malloc(n1 * sizeof(REAL));
        t.r1 = malloc(n1 * sizeof(REAL));
        t.a2 = malloc(n2 * sizeof(REAL));
        t.v = malloc(n2 * sizeof(REAL));
        t.probe = malloc(n2 * sizeof(REAL));
        REAL *ds = malloc(n2 * sizeof(REAL)), *dr = malloc(n1 * sizeof(REAL)), *dx = malloc(nx * sizeof(REAL));
        fill(t.x, nx, 1);
        fill(t.probe, n2, 1);
        fill(t.c1.W, nw1, 0.5);
        fill(t.c1.b, 5, 0.5);
        fill(t.c2.W, nw2, 0.3);
        fill(t.c2.b, 8, 0.3);

        front_obj(&t);
        conv_zero_grad(&t.c1);
        conv_zero_grad(&t.c2);
        caps_squash_backward(t.a2, t.probe, ds, (int)(n2 / CAPS_DIM), CAPS_DIM);
        conv_backward(&t.c2, ds, dr, N);
        relu_backward(t.r1, dr, dr, n1);
        conv_backward(&t.c1, dr, dx, N);

        int bad = 0;
        bad |= report("front end: dx", fd_check(t.x, dx, nx, front_obj, &t), TOL);
        bad |= report("front end: conv1 dW", fd_check(t.c1.W, t.c1.dW, nw1, front_obj, &t), TOL);
        bad |= report("front end: conv1 db", fd_check(t.c1.b, t.c1.db, 5, front_obj, &t), TOL);
        bad |= report("front end: conv2 dW", fd_check(t.c2.W, t.c2.dW, nw2, front_obj, &t), TOL);
        bad |= report("front end: conv2 db", fd_check(t.c2.b, t.c2.db, 8, front_obj, &t), TOL);

        free(t.x); free(t.a1); free(t.r1); free(t.a2); free(t.v); free(t.probe); free(ds); free(dr); free(dx);
        conv_free(&t.c1);
        conv_free(&t.c2);
        return bad;
}

int main(void)
{
        int bad = check_conv(1);
        bad |= check_conv(2);
        bad |= check_front();
        puts(bad ? "FAILED" : "all checks passed");
        return bad;
}
