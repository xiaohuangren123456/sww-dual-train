#ifndef SWW_OPTIMIZER_H
#define SWW_OPTIMIZER_H

#include <stddef.h>

/* weights:  [N] float  (PSRAM 里可写副本, 原地更新)
 * grads:    [N] float  (本次反向算出来的梯度)
 * N:        float 元素总数 (= g_sww_model.weights_total_bytes / sizeof(float))
 * lr:       学习率, e.g. 0.01f */
void sww_optimizer_sgd_step(
    float       *weights,
    const float *grads,
    size_t       N,
    float        lr);

/* 把 gradients 清零 (每个 batch 开头调用) */
void sww_optimizer_grads_zero(float *grads, size_t N);

#endif
