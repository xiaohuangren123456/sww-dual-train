#include "dual_forward.h"

/* ============================================================
 * Core kernels
 * ============================================================ */

/* ------------------------------------------------------------
 * Depthwise convolution kernel
 * ------------------------------------------------------------ */

static void dw_conv1d_kernel(dw_forward_args_t *w)
{
    int L = w->length;
    int C = w->channels;
    int K = w->kernel;
    int S = w->stride;

    int out_len = (L + S - 1) / S;

    int pad_total = (out_len - 1) * S + K - L;

    if (pad_total < 0)
    {
        pad_total = 0;
    }

    int pad_left = pad_total / 2;

    float *input = w->input;
    float *output = w->output;
    float *weight = w->weight;
    float *bias = w->bias;

    int start = w->start_ch;
    int end = w->end_ch;

    for (int t = 0; t < out_len; t++)
    {
        int base = t * S;

        for (int c = start; c < end; c++)
        {
            float sum = bias[c];

            float *wptr = weight + c * K;

            for (int k = 0; k < K; k++)
            {
                int in_t = base + k - pad_left;

                if (in_t < 0 || in_t >= L)
                {
                    continue;
                }

                sum += input[in_t * C + c] * wptr[k];
            }

            output[t * C + c] = sum;
        }
    }
}

/* ------------------------------------------------------------
 * Pointwise convolution kernel
 * ------------------------------------------------------------ */

static void pw_conv1d_kernel(pw_forward_args_t *w)
{
    int L = w->length;
    int Ci = w->in_ch;
    int Co = w->out_ch;

    float *input = w->input;
    float *output = w->output;
    float *weight = w->weight;
    float *bias = w->bias;

    int start = w->start_oc;
    int end = w->end_oc;

    for (int t = 0; t < L; t++)
    {
        float *in_row = &input[t * Ci];
        float *out_row = &output[t * Co];

        for (int oc = start; oc < end; oc++)
        {
            float sum = bias[oc];

            float *wptr = weight + oc * Ci;

            for (int ic = 0; ic < Ci; ic++)
            {
                sum += in_row[ic] * wptr[ic];
            }

            out_row[oc] = sum;
        }
    }
}

/* ============================================================
 * Worker tasks
 * ============================================================ */

/* ------------------------------------------------------------
 * Depthwise worker
 * ------------------------------------------------------------ */

static void dw_worker_task(void *pv)
{
    dw_forward_args_t *w = (dw_forward_args_t *)pv;

#if ENABLE_PROFILE

    uint64_t t0 = esp_timer_get_time();

#endif

    dw_conv1d_kernel(w);

#if ENABLE_PROFILE

    w->exec_us = esp_timer_get_time() - t0;

#endif

    xSemaphoreGive(w->semaphore);

    vTaskDelete(NULL);
}

/* ------------------------------------------------------------
 * Pointwise worker
 * ------------------------------------------------------------ */

static void pw_worker_task(void *pv)
{
    pw_forward_args_t *w = (pw_forward_args_t *)pv;

#if ENABLE_PROFILE

    uint64_t t0 = esp_timer_get_time();

#endif

    pw_conv1d_kernel(w);

#if ENABLE_PROFILE

    w->exec_us = esp_timer_get_time() - t0;

#endif

    xSemaphoreGive(w->semaphore);

    vTaskDelete(NULL);
}

/* ============================================================
 * Single-core execution
 * ============================================================ */

/* ------------------------------------------------------------
 * Depthwise convolution
 * ------------------------------------------------------------ */

forward_profile_t dw_conv1d_forward(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int channels,
    int kernel,
    int stride)
{
    forward_profile_t p = {0};

    dw_forward_args_t args = {
        .input = input,
        .output = output,
        .weight = weight,
        .bias = bias,
        .length = length,
        .channels = channels,
        .kernel = kernel,
        .stride = stride,
        .start_ch = 0,
        .end_ch = channels,
        .semaphore = NULL,
    };

#if ENABLE_PROFILE

    uint64_t t0 = esp_timer_get_time();

#endif

    dw_conv1d_kernel(&args);

#if ENABLE_PROFILE

    p.total_us = esp_timer_get_time() - t0;

#endif

    return p;
}

/* ------------------------------------------------------------
 * Pointwise convolution
 * ------------------------------------------------------------ */

forward_profile_t pw_conv1d_forward(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int in_ch,
    int out_ch)
{
    forward_profile_t p = {0};

    pw_forward_args_t args = {
        .input = input,
        .output = output,
        .weight = weight,
        .bias = bias,
        .length = length,
        .in_ch = in_ch,
        .out_ch = out_ch,
        .start_oc = 0,
        .end_oc = out_ch,
        .semaphore = NULL,
    };

#if ENABLE_PROFILE

    uint64_t t0 = esp_timer_get_time();

#endif

    pw_conv1d_kernel(&args);

#if ENABLE_PROFILE

    p.total_us = esp_timer_get_time() - t0;

#endif

    return p;
}

/* ============================================================
 * Dual-core execution
 * ============================================================ */

/* ------------------------------------------------------------
 * Depthwise convolution
 * ------------------------------------------------------------ */

forward_profile_t dw_conv1d_forward_multicore(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int channels,
    int kernel,
    int stride)
{
    forward_profile_t p = {0};

#if ENABLE_PROFILE

    uint64_t t0 = esp_timer_get_time();

#endif

    int split = channels / 2;

    SemaphoreHandle_t semaphore =
        xSemaphoreCreateCounting(2, 0);

    if (semaphore == NULL)
    {
        return p;
    }

    UBaseType_t priority = uxTaskPriorityGet(NULL);

    BaseType_t core = xPortGetCoreID();

    dw_forward_args_t task0 = {
        .input = input,
        .output = output,
        .weight = weight,
        .bias = bias,
        .length = length,
        .channels = channels,
        .kernel = kernel,
        .stride = stride,
        .start_ch = 0,
        .end_ch = split,
        .semaphore = semaphore,
    };

    dw_forward_args_t task1 = {
        .input = input,
        .output = output,
        .weight = weight,
        .bias = bias,
        .length = length,
        .channels = channels,
        .kernel = kernel,
        .stride = stride,
        .start_ch = split,
        .end_ch = channels,
        .semaphore = semaphore,
    };

#if ENABLE_PROFILE

    task0.exec_us = 0;
    task1.exec_us = 0;

#endif

    xTaskCreatePinnedToCore(
        dw_worker_task,
        "dw_w1",
        CORE_TASK_STACK,
        &task1,
        priority,
        NULL,
        (core + 1) % 2);

    xTaskCreatePinnedToCore(
        dw_worker_task,
        "dw_w0",
        CORE_TASK_STACK,
        &task0,
        priority,
        NULL,
        core);

    xSemaphoreTake(
        semaphore,
        portMAX_DELAY);

    xSemaphoreTake(
        semaphore,
        portMAX_DELAY);

    vSemaphoreDelete(semaphore);

#if ENABLE_PROFILE

    p.total_us = esp_timer_get_time() - t0;

    p.core0_us = task0.exec_us;
    p.core1_us = task1.exec_us;

    uint64_t exec_us =
        (p.core0_us > p.core1_us)
            ? p.core0_us
            : p.core1_us;

    p.sync_us = p.total_us - exec_us;

#endif

    return p;
}

/* ------------------------------------------------------------
 * Pointwise convolution
 * ------------------------------------------------------------ */

forward_profile_t pw_conv1d_forward_multicore(
    float *input,
    float *output,
    float *weight,
    float *bias,
    int length,
    int in_ch,
    int out_ch)
{
    forward_profile_t p = {0};

#if ENABLE_PROFILE

    uint64_t t0 = esp_timer_get_time();

#endif

    int split = out_ch / 2;

    SemaphoreHandle_t semaphore =
        xSemaphoreCreateCounting(2, 0);

    if (semaphore == NULL)
    {
        return p;
    }

    UBaseType_t priority = uxTaskPriorityGet(NULL);

    BaseType_t core = xPortGetCoreID();

    pw_forward_args_t task0 = {
        .input = input,
        .output = output,
        .weight = weight,
        .bias = bias,
        .length = length,
        .in_ch = in_ch,
        .out_ch = out_ch,
        .start_oc = 0,
        .end_oc = split,
        .semaphore = semaphore,
    };

    pw_forward_args_t task1 = {
        .input = input,
        .output = output,
        .weight = weight,
        .bias = bias,
        .length = length,
        .in_ch = in_ch,
        .out_ch = out_ch,
        .start_oc = split,
        .end_oc = out_ch,
        .semaphore = semaphore,
    };

#if ENABLE_PROFILE

    task0.exec_us = 0;
    task1.exec_us = 0;

#endif

    xTaskCreatePinnedToCore(
        pw_worker_task,
        "pw_w1",
        CORE_TASK_STACK,
        &task1,
        priority,
        NULL,
        (core + 1) % 2);

    xTaskCreatePinnedToCore(
        pw_worker_task,
        "pw_w0",
        CORE_TASK_STACK,
        &task0,
        priority,
        NULL,
        core);

    xSemaphoreTake(
        semaphore,
        portMAX_DELAY);

    xSemaphoreTake(
        semaphore,
        portMAX_DELAY);

    vSemaphoreDelete(semaphore);

#if ENABLE_PROFILE

    p.total_us = esp_timer_get_time() - t0;

    p.core0_us = task0.exec_us;
    p.core1_us = task1.exec_us;

    uint64_t exec_us =
        (p.core0_us > p.core1_us)
            ? p.core0_us
            : p.core1_us;

    p.sync_us = p.total_us - exec_us;

#endif

    return p;
}