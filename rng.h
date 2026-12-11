// Small PRNG (splitmix64) for weight init, shuffling and random shifts.

#ifndef RNG_H
#define RNG_H

#include <stdint.h>

#include "caps.h" // REAL

typedef struct {
        uint64_t s;
} Rng;

static inline void rng_seed(Rng *r, uint64_t seed)
{
        r->s = seed;
}

static inline uint64_t rng_next(Rng *r)
{
        uint64_t z = (r->s += 0x9e3779b97f4a7c15u);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
        return z ^ (z >> 31);
}

// uniform in [0, 1)
static inline double rng_unit(Rng *r)
{
        return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

// uniform in [lo, hi)
static inline REAL rng_uniform(Rng *r, REAL lo, REAL hi)
{
        return lo + (REAL)(rng_unit(r) * (double)(hi - lo));
}

// uniform integer in [0, n)
static inline uint32_t rng_below(Rng *r, uint32_t n)
{
        return (uint32_t)(((rng_next(r) >> 32) * n) >> 32);
}

#endif // RNG_H
