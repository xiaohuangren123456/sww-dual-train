/*
 * sww_optimizer.c - In-place SGD parameter update and gradient zeroing
 */
#include "sww_optimizer.h"
#include <string.h>

void sww_optimizer_sgd_step(
    float *weights, const float *grads, size_t N, float lr)
{
    if (N == 0) return;
    for (size_t i = 0; i < N; i++) {
        weights[i] -= lr * grads[i];
    }
}

void sww_optimizer_grads_zero(float *grads, size_t N)
{
    memset(grads, 0, N * sizeof(float));
}
