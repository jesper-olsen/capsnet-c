// Gradient checks for the whole CapsNet (small configuration): analytic gradients of the
// total loss vs central differences, for every parameter tensor, and chunk accumulation.
//
//   cc -std=c23 -O2 -DREAL=double caps.c conv.c dense.c adam.c capsnet.c capsnet_check.c -lm -o capsnet_check
// With BLAS (macOS): add -DCAPS_BLAS -framework Accelerate.

#include "capsnet.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rng.h"

static_assert(sizeof(REAL) == sizeof(double), "build with -DREAL=double");

#define H   1e-6
#define TOL 1e-6

enum { N = 4 };

static const char *const names[CAPSNET_N_PARAMS] = {
        "conv1 W", "conv1 b", "primary conv W", "primary conv b", "digit caps W",
        "decoder1 W", "decoder1 b", "decoder2 W", "decoder2 b", "decoder3 W", "decoder3 b",
};

// loss of the batch, via the training path (which also fills the gradients)
static double loss_of(CapsNet *m, const REAL *x, const uint8_t *labels, int n)
{
        capsnet_zero_grad(m);
        CapsStats st = capsnet_train_chunk(m, x, labels, n, (REAL)1 / n);
        return (st.margin + m->cfg.lam_recon * st.recon) / n;
}

static void randomise(CapsNet *m, Rng *rng)
{
        for (int i = 0; i < CAPSNET_N_PARAMS; i++) {
                REAL scale = i == 4 ? 0.8 : (i % 2 == 1 && i != 4 && i != 5 && i != 7 && i != 9) ? 0.2 : 0.4;
                for (size_t j = 0; j < m->params[i].n; j++)
                        m->params[i].p[j] = rng_uniform(rng, -scale, scale);
        }
}

static CapsNetConfig small_config(void)
{
        return (CapsNetConfig){.img = 12, .c1_k = 3, .c1_ch = 6, .pc_k = 3, .pc_stride = 2, .pc_types = 4,
                               .pc_dim = 4, .n_class = 4, .dig_dim = 6, .routings = 3, .dec1 = 20, .dec2 = 30,
                               .lam_recon = (REAL)0.392};
}

int main(void)
{
        const CapsNetConfig cfg = small_config();
        const int P = cfg.img * cfg.img;
        CapsNet m, ma, mb;
        if (!capsnet_init(&m, &cfg, N, 7) || !capsnet_init(&ma, &cfg, N, 7) || !capsnet_init(&mb, &cfg, N / 2, 7)) {
                fprintf(stderr, "capsnet_init failed\n");
                return 1;
        }

        Rng rng;
        rng_seed(&rng, 99);
        randomise(&m, &rng);
        for (int i = 0; i < CAPSNET_N_PARAMS; i++) {
                memcpy(ma.params[i].p, m.params[i].p, m.params[i].n * sizeof(REAL));
                memcpy(mb.params[i].p, m.params[i].p, m.params[i].n * sizeof(REAL));
        }
        REAL x[N * 144];
        uint8_t labels[N];
        for (int i = 0; i < N * P; i++)
                x[i] = rng_uniform(&rng, 0, 1);
        for (int s = 0; s < N; s++)
                labels[s] = rng_below(&rng, cfg.n_class);

        // analytic gradients, copied out because loss_of() overwrites them
        double base = loss_of(&m, x, labels, N);
        REAL *grad[CAPSNET_N_PARAMS];
        for (int i = 0; i < CAPSNET_N_PARAMS; i++) {
                grad[i] = malloc(m.params[i].n * sizeof(REAL));
                memcpy(grad[i], m.params[i].g, m.params[i].n * sizeof(REAL));
        }
        printf("loss %.6f\n", base);

        int bad = 0;
        for (int i = 0; i < CAPSNET_N_PARAMS; i++) {
                const size_t n = m.params[i].n, stride = n / 300 + 1;
                double max_diff = 0, max_ref = 0;
                for (size_t j = 0; j < n; j += stride) {
                        REAL keep = m.params[i].p[j];
                        m.params[i].p[j] = keep + H;
                        double fp = loss_of(&m, x, labels, N);
                        m.params[i].p[j] = keep - H;
                        double fm = loss_of(&m, x, labels, N);
                        m.params[i].p[j] = keep;
                        max_diff = fmax(max_diff, fabs(grad[i][j] - (fp - fm) / (2 * H)));
                        max_ref = fmax(max_ref, fabs(grad[i][j]));
                }
                double err = max_diff / fmax(max_ref, 1e-12);
                int fail = !(err <= TOL);
                printf("%-16s (%zu of %zu entries) norm-wise err %.3e  %s\n", names[i], (n + stride - 1) / stride, n, err,
                       fail ? "FAIL" : "ok");
                bad |= fail;
        }

        // one chunk of N vs two chunks of N/2: gradients must agree
        capsnet_zero_grad(&ma);
        CapsStats sa = capsnet_train_chunk(&ma, x, labels, N, (REAL)1 / N);
        capsnet_zero_grad(&mb);
        CapsStats sb = capsnet_train_chunk(&mb, x, labels, N / 2, (REAL)1 / N);
        CapsStats sb2 = capsnet_train_chunk(&mb, x + (N / 2) * P, labels + N / 2, N / 2, (REAL)1 / N);
        double max_diff = 0, max_ref = 0;
        for (int i = 0; i < CAPSNET_N_PARAMS; i++)
                for (size_t j = 0; j < ma.params[i].n; j++) {
                        max_diff = fmax(max_diff, fabs(ma.params[i].g[j] - mb.params[i].g[j]));
                        max_ref = fmax(max_ref, fabs(ma.params[i].g[j]));
                }
        double err = max_diff / max_ref;
        bad |= !(err <= 1e-12) | (sa.correct != sb.correct + sb2.correct);
        printf("%-16s norm-wise err %.3e  %s\n", "chunked accumulate", err, err <= 1e-12 ? "ok" : "FAIL");

        puts(bad ? "FAILED" : "all checks passed");
        return bad;
}
