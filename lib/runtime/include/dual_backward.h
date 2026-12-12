#ifndef DUAL_BACKWARD_H
#define DUAL_BACKWARD_H

#include <stdint.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include <string.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_task_wdt.h"
#include "config.h"

typedef struct
{
    float *input;
    float *d_output;
    float *weight;
    float *d_weight;
    float *d_bias;
    float *d_input;

    int length;
    int in_ch;
    int out_ch;

    int start_oc;
    int end_oc;

    SemaphoreHandle_t semaphore;

    uint64_t exec_us;

} pw_backward_weight_args_t;

typedef struct
{
    float *d_output;
    float *weight;
    float *d_input;

    int length;
    int in_ch;
    int out_ch;

    int start_ic;
    int end_ic;

    SemaphoreHandle_t semaphore;

    uint64_t exec_us;

} pw_backward_input_args_t;

typedef struct
{
    float *input;
    float *d_output;
    float *d_weight;
    float *d_bias;

    int length;
    int channels;
    int kernel;
    int stride;

    int start_ch;
    int end_ch;

    SemaphoreHandle_t semaphore;

    uint64_t exec_us;

} dw_backward_weight_args_t;

typedef struct
{
    float *d_output;
    float *weight;
    float *d_input;

    int length;
    int channels;
    int kernel;
    int stride;

    int start_ch;
    int end_ch;

    SemaphoreHandle_t semaphore;

    uint64_t exec_us;

} dw_backward_input_args_t;

/*
 * Backward execution profile.
 *
 * When ENABLE_PROFILE == 1:
 *     These fields contain measured execution times.
 *
 * When ENABLE_PROFILE == 0:
 *     All fields remain zero.
 */
typedef struct
{
    uint64_t weight_us;
    uint64_t input_us;
    uint64_t total_us;

    uint64_t core0_weight_us;
    uint64_t core1_weight_us;

    uint64_t core0_input_us;
    uint64_t core1_input_us;

    uint64_t weight_sync_us;
    uint64_t input_sync_us;

} backward_profile_t;

backward_profile_t pw_conv1d_backward(
    float *input,
    float *d_output,
    float *weight,
    float *d_weight,
    float *d_bias,
    float *d_input,
    int length,
    int in_ch,
    int out_ch);

backward_profile_t pw_conv1d_backward_multicore(
    float *input,
    float *d_output,
    float *weight,
    float *d_weight,
    float *d_bias,
    float *d_input,
    int length,
    int in_ch,
    int out_ch);

backward_profile_t dw_conv1d_backward(
    float *input,
    float *d_output,
    float *weight,
    float *d_weight,
    float *d_bias,
    float *d_input,
    int length,
    int channels,
    int kernel,
    int stride);

backward_profile_t dw_conv1d_backward_multicore(
    float *input,
    float *d_output,
    float *weight,
    float *d_weight,
    float *d_bias,
    float *d_input,
    int length,
    int channels,
    int kernel,
    int stride);

#endif