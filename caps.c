#include "caps.h"

#include <stdlib.h>
#include <string.h>
#include <tgmath.h>

void caps_squash(const REAL *s, REAL *v, int n_vec, int dim)
{
        for (int k = 0; k < n_vec; k++) {
                const REAL *x = s + (size_t)k * dim;
                REAL *y = v + (size_t)k * dim;
                REAL n = 0;
                for (int d = 0; d < dim; d++)
                        n += x[d] * x[d];
                REAL f = n / (1 + n) / sqrt(n + CAPS_EPS);
                for (int d = 0; d < dim; d++)
                        y[d] = f * x[d];
        }
}

// v = f(n) s with n = |s|^2, f(n) = n / ((1 + n) sqrt(n + eps)):
//   ds = f dv + 2 f'(n) (s . dv) s
//   f'(n) = 1 / ((1 + n)^2 q) - n / (2 (1 + n) q^3),  q = sqrt(n + eps)
void caps_squash_backward(const REAL *s, const REAL *dv, REAL *ds, int n_vec, int dim)
{
        for (int k = 0; k < n_vec; k++) {
                const REAL *x = s + (size_t)k * dim;
                const REAL *g = dv + (size_t)k * dim;
                REAL *o = ds + (size_t)k * dim;
                REAL n = 0, dot = 0;
                for (int d = 0; d < dim; d++) {
                        n += x[d] * x[d];
                        dot += x[d] * g[d];
                }
                REAL q = sqrt(n + CAPS_EPS);
                REAL f = n / (1 + n) / q;
                REAL fp = 1 / ((1 + n) * (1 + n) * q) - n / (2 * (1 + n) * q * q * q);
                for (int d = 0; d < dim; d++)
                        o[d] = f * g[d] + 2 * fp * dot * x[d];
        }
}

REAL caps_margin_loss(const REAL *v, int n_class, int dim, int label, REAL *dv)
{
        REAL loss = 0;
        for (int k = 0; k < n_class; k++) {
                const REAL *x = v + (size_t)k * dim;
                REAL n = 0;
                for (int d = 0; d < dim; d++)
                        n += x[d] * x[d];
                REAL len = sqrt(n + CAPS_EPS);
                REAL g; // d(loss)/d(len)
                if (k == label) {
                        REAL m = fmax((REAL)0, CAPS_M_PLUS - len);
                        loss += m * m;
                        g = -2 * m;
                } else {
                        REAL m = fmax((REAL)0, len - CAPS_M_MINUS);
                        loss += CAPS_LAMBDA * m * m;
                        g = 2 * CAPS_LAMBDA * m;
                }
                if (dv)
                        for (int d = 0; d < dim; d++)
                                dv[(size_t)k * dim + d] = g * x[d] / len;
        }
        return loss;
}

bool caps_layer_init(CapsLayer *l, int n_in, int d_in, int n_out, int d_out, int routings)
{
        size_t n = (size_t)n_out * n_in * d_out * d_in;
        *l = (CapsLayer){n_in, d_in, n_out, d_out, routings, calloc(n, sizeof(REAL)), calloc(n, sizeof(REAL))};
        if (!l->W || !l->dW) {
                caps_layer_free(l);
                return false;
        }
        return true;
}

void caps_layer_free(CapsLayer *l)
{
        free(l->W);
        free(l->dW);
        l->W = l->dW = nullptr;
}

void caps_layer_zero_grad(CapsLayer *l)
{
        memset(l->dW, 0, sizeof(REAL) * (size_t)l->n_out * l->n_in * l->d_out * l->d_in);
}

bool caps_cache_init(CapsCache *k, const CapsLayer *l)
{
        size_t no = l->n_out, ni = l->n_in, dout = l->d_out, R = l->routings;
        size_t n_uh = no * ni * dout, n_c = R * no * ni, n_s = R * no * dout, n_ji = no * ni, n_jd = no * dout;
        size_t total = n_uh + n_c + 2 * n_s + n_ji /*b*/ + n_uh /*du_hat*/ + 2 * n_ji /*db, dc*/ + 2 * n_jd;
        REAL *m = calloc(total, sizeof(REAL));
        if (!m) {
                *k = (CapsCache){};
                return false;
        }
        k->mem = m;
        k->u_hat = m;   m += n_uh;
        k->c = m;       m += n_c;
        k->s = m;       m += n_s;
        k->v = m;       m += n_s;
        k->b = m;       m += n_ji;
        k->du_hat = m;  m += n_uh;
        k->db = m;      m += n_ji;
        k->dc = m;      m += n_ji;
        k->dv_tot = m;  m += n_jd;
        k->ds = m;
        return true;
}

void caps_cache_free(CapsCache *k)
{
        free(k->mem);
        *k = (CapsCache){};
}

void caps_layer_forward(const CapsLayer *l, const REAL *u, CapsCache *k)
{
        const size_t no = l->n_out, ni = l->n_in, dout = l->d_out, di = l->d_in;

        // u_hat[j][i] = W[j][i] u[i]
        for (size_t j = 0; j < no; j++)
                for (size_t i = 0; i < ni; i++) {
                        const REAL *w = l->W + (j * ni + i) * dout * di;
                        REAL *uh = k->u_hat + (j * ni + i) * dout;
                        for (size_t a = 0; a < dout; a++) {
                                REAL acc = 0;
                                for (size_t d = 0; d < di; d++)
                                        acc += w[a * di + d] * u[i * di + d];
                                uh[a] = acc;
                        }
                }

        memset(k->b, 0, sizeof(REAL) * no * ni);
        for (int r = 0; r < l->routings; r++) {
                REAL *c = k->c + (size_t)r * no * ni;
                REAL *s = k->s + (size_t)r * no * dout;
                REAL *v = k->v + (size_t)r * no * dout;

                // c[.][i] = softmax over the output capsules of b[.][i]
                for (size_t i = 0; i < ni; i++) {
                        REAL m = k->b[i];
                        for (size_t j = 1; j < no; j++)
                                m = fmax(m, k->b[j * ni + i]);
                        REAL sum = 0;
                        for (size_t j = 0; j < no; j++) {
                                REAL e = exp(k->b[j * ni + i] - m);
                                c[j * ni + i] = e;
                                sum += e;
                        }
                        for (size_t j = 0; j < no; j++)
                                c[j * ni + i] /= sum;
                }

                // s[j] = sum_i c[j][i] u_hat[j][i]
                memset(s, 0, sizeof(REAL) * no * dout);
                for (size_t j = 0; j < no; j++)
                        for (size_t i = 0; i < ni; i++) {
                                const REAL *uh = k->u_hat + (j * ni + i) * dout;
                                REAL cji = c[j * ni + i];
                                for (size_t a = 0; a < dout; a++)
                                        s[j * dout + a] += cji * uh[a];
                        }
                caps_squash(s, v, (int)no, (int)dout);

                // agreement: b[j][i] += v[j] . u_hat[j][i]
                if (r < l->routings - 1)
                        for (size_t j = 0; j < no; j++)
                                for (size_t i = 0; i < ni; i++) {
                                        const REAL *uh = k->u_hat + (j * ni + i) * dout;
                                        REAL dot = 0;
                                        for (size_t a = 0; a < dout; a++)
                                                dot += v[j * dout + a] * uh[a];
                                        k->b[j * ni + i] += dot;
                                }
        }
}

// Reverse-mode through the routing iterations, last to first. With
//   b_0 = 0, c_r = softmax_j(b_r), s_r = sum_i c_r u_hat, v_r = squash(s_r),
//   b_{r+1} = b_r + v_r . u_hat,   output = v_{R-1},
// `db` holds d(loss)/d(b_{r+1}) on entry to iteration r (zero for the last one)
// and d(loss)/d(b_r) on exit.
void caps_layer_backward(CapsLayer *l, const REAL *u, CapsCache *k, const REAL *dv, REAL *du)
{
        const size_t no = l->n_out, ni = l->n_in, dout = l->d_out, di = l->d_in;
        const int R = l->routings;

        memset(k->du_hat, 0, sizeof(REAL) * no * ni * dout);
        memset(k->db, 0, sizeof(REAL) * no * ni);

        for (int r = R - 1; r >= 0; r--) {
                const REAL *c = k->c + (size_t)r * no * ni;
                const REAL *s = k->s + (size_t)r * no * dout;
                const REAL *v = k->v + (size_t)r * no * dout;

                // d(loss)/d(v_r): external gradient (last iteration), or via b_{r+1}
                if (r == R - 1) {
                        memcpy(k->dv_tot, dv, sizeof(REAL) * no * dout);
                } else {
                        memset(k->dv_tot, 0, sizeof(REAL) * no * dout);
                        for (size_t j = 0; j < no; j++)
                                for (size_t i = 0; i < ni; i++) {
                                        const REAL *uh = k->u_hat + (j * ni + i) * dout;
                                        REAL *duh = k->du_hat + (j * ni + i) * dout;
                                        REAL g = k->db[j * ni + i];
                                        for (size_t a = 0; a < dout; a++) {
                                                k->dv_tot[j * dout + a] += g * uh[a];
                                                duh[a] += g * v[j * dout + a];
                                        }
                                }
                }

                caps_squash_backward(s, k->dv_tot, k->ds, (int)no, (int)dout);

                // s_r = sum_i c[j][i] u_hat[j][i]
                for (size_t j = 0; j < no; j++)
                        for (size_t i = 0; i < ni; i++) {
                                const REAL *uh = k->u_hat + (j * ni + i) * dout;
                                REAL *duh = k->du_hat + (j * ni + i) * dout;
                                REAL dot = 0;
                                for (size_t a = 0; a < dout; a++) {
                                        dot += k->ds[j * dout + a] * uh[a];
                                        duh[a] += c[j * ni + i] * k->ds[j * dout + a];
                                }
                                k->dc[j * ni + i] = dot;
                        }

                // softmax over j: db += c * (dc - sum_j c dc)
                for (size_t i = 0; i < ni; i++) {
                        REAL t = 0;
                        for (size_t j = 0; j < no; j++)
                                t += c[j * ni + i] * k->dc[j * ni + i];
                        for (size_t j = 0; j < no; j++)
                                k->db[j * ni + i] += c[j * ni + i] * (k->dc[j * ni + i] - t);
                }
        }

        // u_hat[j][i] = W[j][i] u[i]
        memset(du, 0, sizeof(REAL) * ni * di);
        for (size_t j = 0; j < no; j++)
                for (size_t i = 0; i < ni; i++) {
                        const REAL *w = l->W + (j * ni + i) * dout * di;
                        REAL *dw = l->dW + (j * ni + i) * dout * di;
                        const REAL *g = k->du_hat + (j * ni + i) * dout;
                        for (size_t a = 0; a < dout; a++)
                                for (size_t d = 0; d < di; d++) {
                                        dw[a * di + d] += g[a] * u[i * di + d];
                                        du[i * di + d] += w[a * di + d] * g[a];
                                }
                }
}
