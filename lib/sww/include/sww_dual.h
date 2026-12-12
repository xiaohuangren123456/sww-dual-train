#ifndef SWW_DUAL_H
#define SWW_DUAL_H

#include <stdint.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_err.h"
#include "sww_ops.h"

#define SWW_DUAL_TASK_STACK  4096   /* worker task stack (words) */

/* 双核初始化 — 创建 worker pool (2 个常驻 task + 4 个 semaphore)
 * 必须在首次调用任何 sww_dual_* 之前调用一次.
 * 内部自幂: 已初始化则直接返回 ESP_OK. */
esp_err_t sww_dual_init(void);

/* 双核反初始化 — 删除 worker tasks + 释放 semaphore, 置状态为未初始化.
 * 典型调用时机: deinit 里. */
void sww_dual_deinit(void);

/* ============================================================
 * DW Conv1D Forward / Backward
 *   接口与 sww_ops.h 单核签名完全一致 (不含额外参数),
 *   额外的 core0_us / core1_us 通过独立指针传出.
 *   partition: DW 天然 per-channel 独立, 按 C / 2 切.
 *   写冲突: 零 — 每个 core 写自己通道段的 output / d_weight / d_input.
 * ============================================================ */
void sww_dual_dw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int C, int K,
    uint64_t *core0_us, uint64_t *core1_us);

void sww_dual_dw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight,
    int in_len, int out_len, int C, int K,
    uint64_t *core0_us, uint64_t *core1_us);

/* ============================================================
 * PW Conv1D Forward — 按 Co / 2 切
 *   写冲突: 零 — 每个 core 写自己 oc 段的 output.
 * ============================================================ */
void sww_dual_pw_conv1d_forward(
    const float *input, float *output, const float *weight, const float *bias,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *core0_us, uint64_t *core1_us);

/* ============================================================
 * PW Conv1D Backward
 *   拆为两次独立双核调用 (零 cross-core write conflict):
 *     sww_dual_pw_conv1d_backward_weight()  — 按 Co 分, 写 dWeight + dBias
 *     sww_dual_pw_conv1d_backward_input()   — 按 Ci 分, 写 dInput
 *   两者写完全不相交的 buffer (dWeight[Co, Ci] vs dInput[in_len, Ci]).
 *   weight 参数保持对称 — weight 版内部不使用 (dWeight 公式独立于 weight),
 *   但保留签名一致性方便切换 (main loop 不必知道当前拆的是 weight 还是 input).
 * ============================================================ */
void sww_dual_pw_conv1d_backward_weight(
    const float *input, const float *d_output, const float *weight,
    float *d_weight, float *d_bias,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *core0_us, uint64_t *core1_us);

void sww_dual_pw_conv1d_backward_input(
    const float *input, const float *d_output, const float *weight,
    float *d_input,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *core0_us, uint64_t *core1_us);

#endif /* SWW_DUAL_H */
