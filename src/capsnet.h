// CapsNet for MNIST (Sabour, Frosst, Hinton 2017), following XifengGuo/CapsNet-Keras:
//
//   image -> conv1 (ReLU) -> primary-caps conv -> squash -> digit capsules (routing)
//   decoder: digit capsules masked to the true class -> 512 -> 1024 -> pixels (sigmoid)
//   loss = mean over the batch of margin loss
//        + lam_recon * mean over the batch and pixels of (decoder output - image)^2
//
// The batch is processed in chunks of at most n_max samples; gradients accumulate
// across chunks, so a batch larger than n_max is several calls with grad_scale = 1 / batch.

#ifndef CAPSNET_H
#define CAPSNET_H

#include <stdint.h>

#include "adam.h"
#include "caps.h"
#include "conv.h"
#include "dense.h"

typedef struct {
        int img;                                // square input image side
        int c1_k, c1_ch;                        // conv1 kernel and channels (stride 1, ReLU)
        int pc_k, pc_stride, pc_types, pc_dim;  // primary caps: kernel, stride, capsule types, dimension
        int n_class, dig_dim, routings;         // digit capsules
        int dec1, dec2;                         // decoder hidden sizes (output is img*img, sigmoid)
        REAL lam_recon;                         // reconstruction loss weight
} CapsNetConfig;

// 28x28 MNIST, 256 conv channels, 32 types x 8D primary caps, 10 x 16D digit caps, 3 routings,
// decoder 512-1024, lam_recon 0.392: the Keras defaults.
CapsNetConfig capsnet_mnist_config(void);

enum { CAPSNET_N_PARAMS = 11 };

typedef struct {
        CapsNetConfig cfg;
        int n_max;       // largest chunk
        int n_caps;      // primary capsules per sample
        Conv2D conv1, conv2;
        CapsLayer digit;
        Dense dec1, dec2, dec3;
        // In Keras order: conv1 W,b; primary conv W,b; digit W; decoder dense1 W,b; dense2 W,b; dense3 W,b.
        Param params[CAPSNET_N_PARAMS];
        CapsCache *caches; // one per sample of a chunk
        REAL *buf;         // activations and gradients of a chunk
        REAL *a1, *a2, *u, *du, *ds, *dr, *dv, *masked, *dmasked, *h1, *dh1, *h2, *dh2, *out, *dout;
} CapsNet;

typedef struct {
        double margin;  // sum over the chunk's samples of the margin loss
        double recon;   // sum over the chunk's samples of the mean squared reconstruction error
        int correct;    // samples whose longest digit capsule is the label
} CapsStats;

// Glorot-uniform weights as in Keras, zero biases, from seed.
[[nodiscard]] bool capsnet_init(CapsNet *m, const CapsNetConfig *cfg, int n_max, uint64_t seed);
void capsnet_free(CapsNet *m);
void capsnet_zero_grad(CapsNet *m);

// Forward and backward for n <= n_max samples. x is [n][img*img] in [0, 1]. Adds
// grad_scale * d(loss)/d(parameters) to the gradients, where loss is the per-sample
// loss (margin + lam_recon * mse); use grad_scale = 1 / batch size.
CapsStats capsnet_train_chunk(CapsNet *m, const REAL *x, const uint8_t *labels, int n, REAL grad_scale);

// Number of the n samples whose longest digit capsule is the label. No gradients.
int capsnet_count_correct(CapsNet *m, const REAL *x, const uint8_t *labels, int n);

#endif // CAPSNET_H
