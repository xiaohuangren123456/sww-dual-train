#ifndef SWW_DUAL_H
#define SWW_DUAL_H

#include <stdint.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "esp_err.h"
#include "sww_ops.h"

#define SWW_DUAL_TASK_STACK  4096   /* Worker task stack size in words */

/* Initialize persistent dual-core worker pool (2 tasks + 4 binary semaphores) */
esp_err_t sww_dual_init(void);

/* Tear down worker tasks and semaphores */
void sww_dual_deinit(void);

/* Depthwise Conv1D forward/backward partitioned by channels (C / 2) */
void sww_dual_dw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int C, int K,
    uint64_t *core0_us, uint64_t *core1_us);

void sww_dual_dw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight,
    int in_len, int out_len, int C, int K,
    uint64_t *core0_us, uint64_t *core1_us);

/* Pointwise Conv1D forward partitioned by output channels (Co / 2) */
void sww_dual_pw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *core0_us, uint64_t *core1_us);

/* Pointwise Conv1D backward split into disjoint weight (Co / 2) and input (Ci / 2) passes */
void sww_dual_pw_conv1d_backward_weight(
    const float *input, const float *d_output, const float *weight,
    float *d_weight,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *core0_us, uint64_t *core1_us);

void sww_dual_pw_conv1d_backward_input(
    const float *input, const float *d_output, const float *weight,
    float *d_input,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *core0_us, uint64_t *core1_us);

#endif /* SWW_DUAL_H */
