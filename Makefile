CC  = clang
# gcc < 14 spells the standard c2x: make CC=gcc STD=c2x
STD ?= c23
OPT ?= -O3 -march=native
WARN = -Wall -Wextra
LDLIBS = -lm

# directory containing mnist.h (single-header loader, github.com/jesper-olsen/mnist-c)
MNIST_DIR ?= ../mnist-c

# BLAS for the matrix products (needed for training speed):
#   macOS:  Accelerate, used automatically
#   Linux:  make OPENBLAS=1
#   make BLAS=0 uses plain C loops (fine for the checks, far too slow to train)
UNAME := $(shell uname -s)
BLAS_FLAGS :=
ifneq ($(BLAS),0)
  ifeq ($(UNAME),Darwin)
    BLAS_FLAGS := -DCAPS_BLAS -DACCELERATE_NEW_LAPACK -framework Accelerate
  endif
  ifdef OPENBLAS
    BLAS_FLAGS := -DCAPS_BLAS -lopenblas
  endif
endif

CORE_SRC := caps.c conv.c dense.c adam.c capsnet.c
HEADERS  := $(wildcard *.h)

# gradient checks compare analytic and finite-difference gradients, so they need double precision
CHECK_FLAGS = -std=$(STD) -O2 $(WARN) -DREAL=double

ASTYLE_OPTS := --style=kr --indent=spaces=8 --pad-oper --pad-comma \
               --unpad-brackets --squeeze-ws --suffix=none

.PHONY: all test clean fmt

all: train

train: $(CORE_SRC) train.c $(HEADERS) $(MNIST_DIR)/mnist.h
	$(CC) -std=$(STD) $(OPT) $(WARN) -I$(MNIST_DIR) $(CORE_SRC) train.c $(BLAS_FLAGS) $(LDLIBS) -o $@

caps_check: caps.c caps_check.c $(HEADERS)
	$(CC) $(CHECK_FLAGS) caps.c caps_check.c $(LDLIBS) -o $@

conv_check: caps.c conv.c conv_check.c $(HEADERS)
	$(CC) $(CHECK_FLAGS) caps.c conv.c conv_check.c $(BLAS_FLAGS) $(LDLIBS) -o $@

capsnet_check: $(CORE_SRC) capsnet_check.c $(HEADERS)
	$(CC) $(CHECK_FLAGS) $(CORE_SRC) capsnet_check.c $(BLAS_FLAGS) $(LDLIBS) -o $@

test: caps_check conv_check capsnet_check
	./caps_check && ./conv_check && ./capsnet_check

clean:
	rm -f train caps_check conv_check capsnet_check

fmt:
	astyle $(ASTYLE_OPTS) $(wildcard *.c *.h)
