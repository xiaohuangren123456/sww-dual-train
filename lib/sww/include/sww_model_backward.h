#ifndef SWW_MODEL_BACKWARD_H
#define SWW_MODEL_BACKWARD_H

#include <stdbool.h>
#include "sww_model_loader.h"

/* profiling: 每层 dW 写回的梯度地址和 size 由 runtime 管 */
typedef struct {
    uint64_t layer_us[32];
    uint64_t core0_us[32];
    uint64_t core1_us[32];
    int      layer_idx[32];
    int      count;
    uint64_t total_us;
} sww_bwd_profile_t;

/* 执行一次完整 backward.
 * dlogits: [NUM_CLASSES], 由 sww_softmax_cross_entropy 算出
 * training: 必须 true (BN backward 依赖训练时的 batch stats)
 * 返回 total_us, profile 可选 */
uint64_t sww_model_backward_run(
    const float      *dlogits,
    bool              training,
    sww_bwd_profile_t *profile);

#endif
