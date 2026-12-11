# capsnet-c

A capsule network for MNIST in C23 ("Dynamic Routing Between Capsules",
Sabour, Frosst & Hinton, 2017), with hand-written backpropagation. The only
dependencies are the single-header loader
[mnist-c](https://github.com/jesper-olsen/mnist-c) and, optionally, BLAS.

The network: 9x9 conv (256 channels, ReLU) -> primary capsules (9x9 conv, stride 2,
32 types of 8D capsules, squash) -> 10 digit capsules of 16D with 3 routing
iterations, plus a 512-1024-784 reconstruction decoder fed with the true-class
capsule. Loss: margin loss (m+ 0.9, m- 0.1, lambda 0.5) + 0.392 x mean squared
reconstruction error (the paper's 0.0005 x summed squared error). 8.2M parameters.
Adam (eps 1e-8), learning rate 1e-3 x decay^epoch, batch 100, Glorot-uniform
initialisation, random whole-pixel shifts of the training images (zero fill).

## Results

Test accuracy on the 10,000 MNIST test images, evaluated after every epoch. No
early stopping or model selection: final epoch and mean of the last 10 epochs.

| epochs | lr decay | shift | seed | final | last 10 |
|-------:|---------:|------:|-----:|------:|--------:|
| 100    | 0.97     | 1     | 1    | 99.58 | 99.59   |
| 100    | 0.97     | 1     | 3    | 99.39 | 99.42   |
| 100    | 0.97     | 2     | 1    | 99.57 | 99.58   |
| 50     | 0.9      | 1     | 1    | 99.53 | 99.54   |
| 50     | 0.9      | 1     | 3    | 99.34 | 99.31   |

The paper reports 0.25% error (99.75%). Shift 1 and shift 2 are indistinguishable. 
About 170 s per epoch on a MacBook Air M5 with Accelerate, so roughly 5 hours for 100 epochs.

## Build

Needs a C23 compiler (`nullptr`, `[[nodiscard]]`, `bool` as keyword): developed with
Apple clang; gcc 13 also compiles it with `make CC=gcc STD=c2x`.

```
make                   # builds ./train
make test              # gradient checks (finite differences, double precision)
make clean
```

`mnist.h` is looked up in `../mnist-c` (`make MNIST_DIR=...` to change). BLAS: Accelerate
on macOS (automatic), `make OPENBLAS=1` on Linux, `make BLAS=0` for plain C loops,
which is fine for the checks but far too slow for training.

## Run

`MNIST/` holds the four uncompressed IDX files (`train-images-idx3-ubyte`,
`train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`, `t10k-labels-idx1-ubyte`).

```
./train MNIST --epochs 100 --lr_decay 0.97 --shift 1 --seed 1
```

Options and defaults: `--epochs 50 --batch 100 --chunk 50 --lr 1e-3 --lr_decay 0.9
--lam_recon 0.392 --routings 3 --shift 2 --seed 1 --log_every 100`. A batch is
processed in chunks of `--chunk` samples (memory grows by about 3 MB per sample in
a chunk) with gradient accumulation; the result does not depend on the chunk size.
Runs are deterministic for a given seed.

## Notes

- Training starts on a plateau: all capsule lengths are about 0 and the gradients are
  far below Adam's epsilon, so epsilon sets how fast training leaves it (1e-8 is
  TensorFlow's default; with Keras's 1e-7, seed 1 needed about three times as many
  steps). How long the plateau lasts still depends on the seed: seed 1 leaves it
  within the first epoch, seed 3 after 9 epochs and ends 0.17 points lower. The
  learning rate decays every epoch, so a late start is not fully made up.
- Gradients are checked against finite differences for the capsule layer, the conv
  front end and the whole model (`make test`, errors around 1e-9 in double). During
  development the model was also compared with the CapsNet-Keras port: from identical
  weights and batches, outputs, gradients and Adam updates agree to float32 precision.
- Not included: saving/loading weights, an inference or reconstruction mode, threading
  (the capsule layer runs on one core).

## Files

```
Makefile
src/
  caps.[ch]      squash, routing layer, margin loss
  conv.[ch]      convolution (im2col + GEMM), ReLU
  dense.[ch]     fully connected layer, sigmoid
  adam.[ch]      Adam
  capsnet.[ch]   the model: forward/backward, initialisation
  gemm.h         matrix product: plain C or CBLAS
  rng.h          splitmix64
  train.c        training program
  *_check.c      gradient checks
```
