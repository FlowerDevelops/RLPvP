#ifndef PVPRL_UTIL_H
#define PVPRL_UTIL_H
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
static inline float clampf(float v, float lo, float hi){ return v < lo ? lo : (v > hi ? hi : v); }
static inline float randf01(unsigned int *seed){ return (float)rand_r(seed) / (float)RAND_MAX; }
static inline float randn(unsigned int *seed){
    /* Box-Muller */
    float u1 = fmaxf(1e-7f, randf01(seed));
    float u2 = randf01(seed);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}
static inline int argmaxf(const float *v, int n){ int b=0; for(int i=1;i<n;i++) if(v[i]>v[b]) b=i; return b; }
#endif
