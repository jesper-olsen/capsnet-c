#include "capsnet.h"

#include <stdlib.h>
#include <string.h>
#include <tgmath.h>

#include "rng.h"

CapsNetConfig capsnet_mnist_config(void)
{
        return (CapsNetConfig){.img = 28, .c1_k = 9, .c1_ch = 256,
                               .pc_k = 9, .pc_stride = 2, .pc_types = 32, .pc_dim = 8,
                               .n_class = 10, .dig_dim = 16, .routings = 3,
                               .dec1 = 512, .dec2 = 1024, .lam_recon = (REAL)0.392};
}

// Keras glorot_uniform: U(-limit, limit), limit = sqrt(6 / (fan_in + fan_out)).
static void glorot(REAL *w, size_t n, double fan_in, double fan_out, Rng *rng)
{
        const REAL limit = (REAL)sqrt(6.0 / (fan_in + fan_out));
        for (size_t i = 0; i < n; i++)
                w[i] = rng_uniform(rng, -limit, limit);
}

static size_t n_conv_w(const Conv2D *c)
{
        return (size_t)c->k * c->k * c->cin * c->cout;
}

bool capsnet_init(CapsNet *m, const CapsNetConfig *cfg, int n_max, uint64_t seed)
{
        *m = (CapsNet){.cfg = *cfg, .n_max = n_max};
        const CapsNetConfig *c = &m->cfg;
        const int K = c->n_class, D = c->dig_dim, P = c->img * c->img;

        if (!conv_init(&m->conv1, c->img, c->img, 1, c->c1_k, 1, c->c1_ch, n_max) ||
            !conv_init(&m->conv2, m->conv1.ho, m->conv1.wo, c->c1_ch, c->pc_k, c->pc_stride,
                       c->pc_types * c->pc_dim, n_max))
                goto fail;
        m->n_caps = m->conv2.ho * m->conv2.wo * c->pc_types;
        if (!caps_layer_init(&m->digit, m->n_caps, c->pc_dim, K, D, c->routings) ||
            !dense_init(&m->dec1, K * D, c->dec1) || !dense_init(&m->dec2, c->dec1, c->dec2) ||
            !dense_init(&m->dec3, c->dec2, P))
                goto fail;

        m->caches = calloc(n_max, sizeof *m->caches);
        if (!m->caches)
                goto fail;
        for (int s = 0; s < n_max; s++)
                if (!caps_cache_init(&m->caches[s], &m->digit))
                        goto fail;

        const size_t N = n_max, per_u = (size_t)m->n_caps * c->pc_dim, a1 = N * m->conv1.ho * m->conv1.wo * c->c1_ch,
                     a2 = N * m->conv2.ho * m->conv2.wo * m->conv2.cout, kd = N * K * D;
        struct { REAL **p; size_t n; } bufs[] = {
                {&m->a1, a1}, {&m->dr, a1}, {&m->a2, a2}, {&m->ds, a2}, {&m->u, N * per_u}, {&m->du, N * per_u},
                {&m->dv, kd}, {&m->masked, kd}, {&m->dmasked, kd},
                {&m->h1, N * c->dec1}, {&m->dh1, N * c->dec1}, {&m->h2, N * c->dec2}, {&m->dh2, N * c->dec2},
                {&m->out, N * P}, {&m->dout, N * P},
        };
        size_t total = 0;
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++)
                total += bufs[i].n;
        m->buf = calloc(total, sizeof(REAL));
        if (!m->buf)
                goto fail;
        REAL *at = m->buf;
        for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) {
                *bufs[i].p = at;
                at += bufs[i].n;
        }

        // Keras Glorot: conv fans include the kernel area; for the 4-D capsule weight
        // [n_out][n_in][d_out][d_in] the "receptive field" is n_out * n_in, fan_in = d_out * rf, fan_out = d_in * rf.
        Rng rng;
        rng_seed(&rng, seed);
        const double k1 = (double)c->c1_k * c->c1_k, k2 = (double)c->pc_k * c->pc_k;
        glorot(m->conv1.W, n_conv_w(&m->conv1), k1, k1 * c->c1_ch, &rng);
        glorot(m->conv2.W, n_conv_w(&m->conv2), k2 * c->c1_ch, k2 * m->conv2.cout, &rng);
        const double rf = (double)K * m->n_caps;
        glorot(m->digit.W, (size_t)K * m->n_caps * D * c->pc_dim, D * rf, c->pc_dim * rf, &rng);
        glorot(m->dec1.W, (size_t)K * D * c->dec1, K * D, c->dec1, &rng);
        glorot(m->dec2.W, (size_t)c->dec1 * c->dec2, c->dec1, c->dec2, &rng);
        glorot(m->dec3.W, (size_t)c->dec2 * P, c->dec2, P, &rng);

        m->params[0] = (Param){m->conv1.W, m->conv1.dW, n_conv_w(&m->conv1)};
        m->params[1] = (Param){m->conv1.b, m->conv1.db, (size_t)m->conv1.cout};
        m->params[2] = (Param){m->conv2.W, m->conv2.dW, n_conv_w(&m->conv2)};
        m->params[3] = (Param){m->conv2.b, m->conv2.db, (size_t)m->conv2.cout};
        m->params[4] = (Param){m->digit.W, m->digit.dW, (size_t)K * m->n_caps * D * c->pc_dim};
        Dense *dec[3] = {&m->dec1, &m->dec2, &m->dec3};
        for (int i = 0; i < 3; i++) {
                m->params[5 + 2 * i] = (Param){dec[i]->W, dec[i]->dW, (size_t)dec[i]->in * dec[i]->out};
                m->params[6 + 2 * i] = (Param){dec[i]->b, dec[i]->db, (size_t)dec[i]->out};
        }
        return true;

fail:
        capsnet_free(m);
        return false;
}

void capsnet_free(CapsNet *m)
{
        conv_free(&m->conv1);
        conv_free(&m->conv2);
        caps_layer_free(&m->digit);
        dense_free(&m->dec1);
        dense_free(&m->dec2);
        dense_free(&m->dec3);
        if (m->caches)
                for (int s = 0; s < m->n_max; s++)
                        caps_cache_free(&m->caches[s]);
        free(m->caches);
        free(m->buf);
        *m = (CapsNet){};
}

void capsnet_zero_grad(CapsNet *m)
{
        conv_zero_grad(&m->conv1);
        conv_zero_grad(&m->conv2);
        caps_layer_zero_grad(&m->digit);
        dense_zero_grad(&m->dec1);
        dense_zero_grad(&m->dec2);
        dense_zero_grad(&m->dec3);
}

// conv1 -> ReLU -> primary conv -> squash -> digit capsules, for n samples. The primary conv output
// [ho][wo][types*dim] is already the capsule array [ho*wo*types][dim] (channel = type * dim + d).
static void forward(CapsNet *m, const REAL *x, int n)
{
        const CapsNetConfig *c = &m->cfg;
        conv_forward(&m->conv1, x, m->a1, n);
        relu_forward(m->a1, m->a1, (size_t)n * m->conv1.ho * m->conv1.wo * m->conv1.cout);
        conv_forward(&m->conv2, m->a1, m->a2, n);
        caps_squash(m->a2, m->u, n * m->n_caps, c->pc_dim);
        const size_t per = (size_t)m->n_caps * c->pc_dim;
        for (int s = 0; s < n; s++)
                caps_layer_forward(&m->digit, m->u + s * per, &m->caches[s]);
}

// Index of the longest digit capsule (the length is monotone in the squared norm).
static int predict(const CapsNet *m, int s)
{
        const int K = m->cfg.n_class, D = m->cfg.dig_dim;
        const REAL *v = caps_output(&m->digit, &m->caches[s]);
        int best = 0;
        REAL best_n = -1;
        for (int k = 0; k < K; k++) {
                REAL nk = 0;
                for (int d = 0; d < D; d++)
                        nk += v[k * D + d] * v[k * D + d];
                if (nk > best_n) {
                        best_n = nk;
                        best = k;
                }
        }
        return best;
}

int capsnet_count_correct(CapsNet *m, const REAL *x, const uint8_t *labels, int n)
{
        forward(m, x, n);
        int correct = 0;
        for (int s = 0; s < n; s++)
                correct += predict(m, s) == labels[s];
        return correct;
}

CapsStats capsnet_train_chunk(CapsNet *m, const REAL *x, const uint8_t *labels, int n, REAL grad_scale)
{
        const CapsNetConfig *c = &m->cfg;
        const int K = c->n_class, D = c->dig_dim, P = c->img * c->img;
        const size_t KD = (size_t)K * D;
        CapsStats st = {};

        forward(m, x, n);

        // margin loss, and the decoder input: the true class's capsule, all others zeroed
        memset(m->masked, 0, sizeof(REAL) * n * KD);
        for (int s = 0; s < n; s++) {
                const REAL *v = caps_output(&m->digit, &m->caches[s]);
                st.margin += caps_margin_loss(v, K, D, labels[s], m->dv + s * KD);
                st.correct += predict(m, s) == labels[s];
                memcpy(m->masked + s * KD + (size_t)labels[s] * D, v + (size_t)labels[s] * D, sizeof(REAL) * D);
        }

        // decoder
        dense_forward(&m->dec1, m->masked, m->h1, n);
        relu_forward(m->h1, m->h1, (size_t)n * c->dec1);
        dense_forward(&m->dec2, m->h1, m->h2, n);
        relu_forward(m->h2, m->h2, (size_t)n * c->dec2);
        dense_forward(&m->dec3, m->h2, m->out, n);
        sigmoid_forward(m->out, m->out, (size_t)n * P);

        // reconstruction loss and its gradient: d/d(out) of lam * mean_pixels (out - x)^2, scaled
        for (int s = 0; s < n; s++) {
                double e = 0;
                for (int p = 0; p < P; p++) {
                        REAL diff = m->out[(size_t)s * P + p] - x[(size_t)s * P + p];
                        e += (double)diff * diff;
                        m->dout[(size_t)s * P + p] = 2 * c->lam_recon * grad_scale * diff / P;
                }
                st.recon += e / P;
        }

        // decoder backward; dmasked is the gradient w.r.t. the masked capsule vector
        sigmoid_backward(m->out, m->dout, m->dout, (size_t)n * P);
        dense_backward(&m->dec3, m->h2, m->dout, m->dh2, n);
        relu_backward(m->h2, m->dh2, m->dh2, (size_t)n * c->dec2);
        dense_backward(&m->dec2, m->h1, m->dh2, m->dh1, n);
        relu_backward(m->h1, m->dh1, m->dh1, (size_t)n * c->dec1);
        dense_backward(&m->dec1, m->masked, m->dh1, m->dmasked, n);

        // digit capsules: margin gradient plus the decoder's gradient on the true class's capsule
        const size_t per = (size_t)m->n_caps * c->pc_dim;
        for (int s = 0; s < n; s++) {
                REAL *dv = m->dv + s * KD;
                for (size_t i = 0; i < KD; i++)
                        dv[i] *= grad_scale;
                for (int d = 0; d < D; d++)
                        dv[(size_t)labels[s] * D + d] += m->dmasked[s * KD + (size_t)labels[s] * D + d];
                caps_layer_backward(&m->digit, m->u + s * per, &m->caches[s], dv, m->du + s * per);
        }

        // primary capsules and conv layers
        caps_squash_backward(m->a2, m->du, m->ds, n * m->n_caps, c->pc_dim);
        conv_backward(&m->conv2, m->ds, m->dr, n);
        relu_backward(m->a1, m->dr, m->dr, (size_t)n * m->conv1.ho * m->conv1.wo * m->conv1.cout);
        conv_backward(&m->conv1, m->dr, nullptr, n);
        return st;
}
