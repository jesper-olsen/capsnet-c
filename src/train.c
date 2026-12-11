// Train CapsNet on MNIST, as CapsNet-Keras does by default:
// Adam, lr = lr0 * lr_decay^epoch, batch 100, random shifts of up to 2 pixels, reconstruction weight 0.392.
//
//   ./train MNIST [--epochs 50] [--batch 100] [--chunk 50] [--lr 1e-3] [--lr_decay 0.9]
//                 [--lam_recon 0.392] [--routings 3] [--shift 2] [--seed 1] [--log_every 100]
//
// Augmentation: by default whole-pixel shifts, uniform in -shift..shift on both axes (sharp images).
//
// A batch is processed in chunks of --chunk samples with gradient accumulation (memory use
// scales with the chunk size, about 3 MB per sample; the result does not depend on it).

#define MNIST_IMPLEMENTATION
#include "mnist.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "capsnet.h"
#include "rng.h"

typedef struct {
        const char *dir;
        int epochs, batch, chunk, routings, log_every;
        double shift, lr, lr_decay, lam_recon;
        uint64_t seed;
} Options;

static double now(void)
{
        struct timespec ts;
        timespec_get(&ts, TIME_UTC);
        return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static bool parse(int argc, char **argv, Options *o)
{
        *o = (Options){.epochs = 50, .batch = 100, .chunk = 50, .routings = 3, .shift = 0, .log_every = 100,
                       .lr = 1e-3, .lr_decay = 0.9, .lam_recon = 0.392, .seed = 1};
        for (int i = 1; i < argc; i++) {
                const char *a = argv[i];
                if (a[0] != '-') {
                        if (o->dir)
                                return false;
                        o->dir = a;
                        continue;
                }
                if (i + 1 >= argc)
                        return false;
                const char *v = argv[++i];
                if (!strcmp(a, "--epochs")) o->epochs = atoi(v);
                else if (!strcmp(a, "--batch")) o->batch = atoi(v);
                else if (!strcmp(a, "--chunk")) o->chunk = atoi(v);
                else if (!strcmp(a, "--routings")) o->routings = atoi(v);
                else if (!strcmp(a, "--shift")) o->shift = atof(v);
                else if (!strcmp(a, "--log_every")) o->log_every = atoi(v);
                else if (!strcmp(a, "--lr")) o->lr = atof(v);
                else if (!strcmp(a, "--lr_decay")) o->lr_decay = atof(v);
                else if (!strcmp(a, "--lam_recon")) o->lam_recon = atof(v);
                else if (!strcmp(a, "--seed")) o->seed = strtoull(v, nullptr, 10);
                else return false;
        }
        return o->dir && o->epochs > 0 && o->batch > 0 && o->chunk > 0 && o->routings > 0 && o->shift >= 0;
}

// x[j] = pixels of the image (shifted by (sx, sy)) scaled to [0, 1]
static void to_real(REAL *x, const MnistImage *img, int sx, int sy)
{
        MnistImage s = (sx || sy) ? mnist_shifted(img, sx, sy) : *img;
        for (int p = 0; p < MNIST_PIXELS; p++)
                x[p] = (REAL)s.pixels[p] * (REAL)(1.0 / 255.0);
}

int main(int argc, char **argv)
{
        Options o;
        if (!parse(argc, argv, &o)) {
                fprintf(stderr, "usage: %s MNIST_DIR [--epochs N] [--batch N] [--chunk N] [--lr X] [--lr_decay X]\n"
                                "       [--lam_recon X] [--routings N] [--shift X] [--seed N] [--log_every N]\n", argv[0]);
                return 2;
        }

        Mnist data;
        MnistError e = mnist_load(&data, o.dir);
        if (e.kind != MNIST_OK) {
                char msg[256];
                mnist_error_format(msg, sizeof msg, &e);
                fprintf(stderr, "cannot load MNIST from %s: %s\n", o.dir, msg);
                return 1;
        }
        if (o.chunk > o.batch)
                o.chunk = o.batch;

        CapsNetConfig cfg = capsnet_mnist_config();
        cfg.routings = o.routings;
        cfg.lam_recon = (REAL)o.lam_recon;
        CapsNet m;
        Adam adam;
        if (!capsnet_init(&m, &cfg, o.chunk, o.seed) || !adam_init(&adam, m.params, CAPSNET_N_PARAMS)) {
                fprintf(stderr, "out of memory\n");
                return 1;
        }
        Rng rng;
        rng_seed(&rng, o.seed ^ 0x5851f42d4c957f2du);

        const int P = MNIST_PIXELS;
        const size_t n_train = data.n_train;
        const int steps = (int)(n_train / (size_t)o.batch);
        size_t *perm = malloc(n_train * sizeof *perm);
        REAL *x = malloc((size_t)o.chunk * P * sizeof *x);
        uint8_t *labels = malloc(o.chunk);
        if (!perm || !x || !labels) {
                fprintf(stderr, "out of memory\n");
                return 1;
        }
        printf("train %zu, test %zu, batch %d (chunks of %d), %d steps/epoch, shift %g pixels, routings %d, seed %llu\n",
               n_train, data.n_test, o.batch, o.chunk, steps, o.shift, 
               o.routings, (unsigned long long)o.seed);
        fflush(stdout);

        for (int epoch = 0; epoch < o.epochs; epoch++) {
                const double lr = o.lr * pow(o.lr_decay, epoch), t0 = now();
                for (size_t i = 0; i < n_train; i++)
                        perm[i] = i;
                for (size_t i = n_train - 1; i > 0; i--) { // Fisher-Yates
                        size_t j = rng_below(&rng, (uint32_t)(i + 1));
                        size_t t = perm[i];
                        perm[i] = perm[j];
                        perm[j] = t;
                }

                double margin = 0, recon = 0;
                long correct = 0, seen = 0;
                for (int step = 0; step < steps; step++) {
                        capsnet_zero_grad(&m);
                        for (int off = 0; off < o.batch; off += o.chunk) {
                                const int n = o.batch - off < o.chunk ? o.batch - off : o.chunk;
                                for (int j = 0; j < n; j++) {
                                        size_t idx = perm[(size_t)step * o.batch + off + j];
                                        const int smax = (int)o.shift;
                                        int sx = 0, sy = 0;
                                        if (smax) {
                                                sx = (int)rng_below(&rng, 2 * smax + 1) - smax;
                                                sy = (int)rng_below(&rng, 2 * smax + 1) - smax;
                                        }
                                        to_real(x + (size_t)j * P, &data.train_images[idx], sx, sy);
                                        labels[j] = data.train_labels[idx];
                                }
                                CapsStats st = capsnet_train_chunk(&m, x, labels, n, (REAL)1 / (REAL)o.batch);
                                margin += st.margin;
                                recon += st.recon;
                                correct += st.correct;
                                seen += n;
                        }
                        adam_step(&adam, (REAL)lr);
                        if (o.log_every > 0 && (step + 1) % o.log_every == 0 && step + 1 < steps) {
                                printf("  epoch %d step %d/%d  loss %.5f  train_acc %.4f  %.0fs\n", epoch + 1, step + 1, steps,
                                       (margin + cfg.lam_recon * recon) / (double)seen, (double)correct / (double)seen,
                                       now() - t0);
                                fflush(stdout);
                        }
                }

                long test_correct = 0;
                for (size_t off = 0; off < data.n_test; off += (size_t)o.chunk) {
                        const int n = (int)(data.n_test - off < (size_t)o.chunk ? data.n_test - off : (size_t)o.chunk);
                        for (int j = 0; j < n; j++) {
                                to_real(x + (size_t)j * P, &data.test_images[off + j], 0, 0);
                                labels[j] = data.test_labels[off + j];
                        }
                        test_correct += capsnet_count_correct(&m, x, labels, n);
                }
                printf("epoch %2d/%d  lr %.3e  loss %.5f (margin %.5f, recon %.5f)  train_acc %.4f  test_acc %.4f  %.0fs\n",
                       epoch + 1, o.epochs, lr, (margin + cfg.lam_recon * recon) / (double)seen, margin / (double)seen,
                       recon / (double)seen, (double)correct / (double)seen, (double)test_correct / (double)data.n_test,
                       now() - t0);
                fflush(stdout);
        }

        free(perm);
        free(x);
        free(labels);
        adam_free(&adam);
        capsnet_free(&m);
        mnist_free(&data);
        return 0;
}
