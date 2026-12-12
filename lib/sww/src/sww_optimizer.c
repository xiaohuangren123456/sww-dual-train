#include "sww_optimizer.h"

void sww_optimizer_sgd_step(
    float *weights, const float *grads, size_t N, float lr)
{
    for (size_t i = 0; i < N; i++) {
        weights[i] -= lr * grads[i];
    }
}

void sww_optimizer_grads_zero(float *grads, size_t N)
{
    for (size_t i = 0; i < N; i++) grads[i] = 0.0f;
}
