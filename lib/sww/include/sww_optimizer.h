#ifndef SWW_OPTIMIZER_H
#define SWW_OPTIMIZER_H

#include <stddef.h>

/* In-place SGD parameter update: weights[i] -= lr * grads[i] */
void sww_optimizer_sgd_step(float *weights, const float *grads, size_t N, float lr);

/* Zero out gradient buffer */
void sww_optimizer_grads_zero(float *grads, size_t N);

#endif
