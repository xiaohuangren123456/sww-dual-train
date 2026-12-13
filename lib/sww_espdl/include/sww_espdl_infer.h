#ifndef SWW_ESPDL_INFER_H
#define SWW_ESPDL_INFER_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    SWW_ESPDL_SINGLE_CORE = 0,
    SWW_ESPDL_MULTI_CORE  = 1,
} sww_espdl_mode_t;

/**
 * @brief 初始化 ESP-DL 模型 (从 .rodata 或 Flash 分区加载 .espdl)
 */
esp_err_t sww_espdl_init(void);

/**
 * @brief 执行一次 INT8 前向推理 (内部完成 FP32->INT8 量化与 INT8->FP32 反量化)
 * @param input_tc   输入样本 [30, 40] (时间优先, 与 ds_train 一致)
 * @param logits_out 输出类别得分 [3] (FP32)
 * @param mode       单核或双核执行模式 (对应 ESP-DL RUNTIME_MODE_SINGLE/MULTI_CORE)
 * @param infer_us   输出推理耗时 (us, 可为 NULL)
 */
esp_err_t sww_espdl_run(const float *input_tc,
                        float *logits_out,
                        sww_espdl_mode_t mode,
                        uint64_t *infer_us);

/**
 * @brief 释放 ESP-DL 模型与内部缓冲区
 */
void sww_espdl_deinit(void);

#ifdef __cplusplus
}
#endif

#endif /* SWW_ESPDL_INFER_H */
