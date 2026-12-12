#ifndef DUAL_FORWARD_H
#define DUAL_FORWARD_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <stdio.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"
#include "config.h"

/* ============================================================
 * Depthwise convolution arguments
 * ============================================================ */

typedef struct
{
    float *input;
    float *output;
    float *weight;
    float *bias;

    int length;
    int channels;
    int kernel;
    int stride;

    int start_ch;
    int end_ch;

    SemaphoreHandle_t semaphore;
    uint64_t exec_us;

} dw_forward_args_t;

/* ============================================================
 * Pointwise convolution arguments
 * ============================================================ */

typedef struct
{
    float *input;
    float *output;
    float *weight;
    float *bias;

    int length;
    int in_ch;
    int out_ch;

    int start_oc;
    int end_oc;

    SemaphoreHandle_t semaphore;
    uint64_t exec_us;

} pw_forward_args_t;

/* ============================================================
 * Forward profiling information
 *
 * The same interface is used for both profiled and
 * non-profiled experiments.
 *
 * When ENABLE_PROFILE == 0, all fields remain zero.
 * ============================================================ */

typedef struct
{
    uint64_t total_us;
    uint64_t core0_us;
    uint64_t core1_us;
    uint64_t sync_us;

} forward_profile_t;

/* ============================================================
 * Depthwise convolution
 * ============================================================ */

forward_profile_t dw_conv1d_forward(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int channels,
    int kernel,
    int stride);

forward_profile_t dw_conv1d_forward_multicore(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int channels,
    int kernel,
    int stride);

/* ============================================================
 * Pointwise convolution
 * ============================================================ */

forward_profile_t pw_conv1d_forward(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int in_ch,
    int out_ch);

forward_profile_t pw_conv1d_forward_multicore(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int in_ch,
    int out_ch);

#endif