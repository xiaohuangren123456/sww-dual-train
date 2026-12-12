#ifndef SWW_MODEL_FORWARD_H
#define SWW_MODEL_FORWARD_H

#include <stdbool.h>
#include "sww_model_loader.h"

/* 每层 profiling 记录 (us) */
typedef struct {
    uint64_t layer_us[32];   /* 该层总耗时 (wall time) */
    uint64_t core0_us[32];   /* 双核: core0 耗时 (单核层=0) */
    uint64_t core1_us[32];   /* 双核: core1 耗时 (单核层=0) */
    int      layer_idx[32];  /* 该层原始 forward 索引 (backward 时反向执行, 用于 print) */
    int      count;
    uint64_t total_us;
} sww_fwd_profile_t;

/* 执行一次完整 forward.
 * input:  [INPUT_LEN] float
 * logits: [NUM_CLASSES] float (输出)
 * training: true=BN 算 batch stats + 启用 Dropout, false=BN 用 running + 不 Dropout
 * 返回 total_us, 各层耗时存 profile (可选, 传 NULL 不记录) */
uint64_t sww_model_forward_run(
    const float          *input,
    float                *logits,
    bool                  training,
    sww_fwd_profile_t     *profile);

/* 打印前 n 层 forward 中间输出的前 k 个元素 (用于 PC 精度验证) */
void sww_model_forward_dump(
    int layer_idx,
    int n_elements,
    const char *label);

#endif /* SWW_MODEL_FORWARD_H */
