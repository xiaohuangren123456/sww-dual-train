#include "dual_backward.h"

/* ============================================================
 * PWConv backward kernels
 * ============================================================ */

static void pw_backward_weight_kernel(
    float *input,
    float *d_output,
    float *d_weight,
    float *d_bias,
    int length,
    int in_ch,
    int out_ch,
    int start_oc,
    int end_oc)
{
    for (int oc = start_oc; oc < end_oc; oc++)
    {
        float *dw_row = &d_weight[oc * in_ch];
        float bias_sum = 0.f;

        for (int l = 0; l < length; l++)
        {
            float d_out = d_output[l * out_ch + oc];
            float *in_row = &input[l * in_ch];

            bias_sum += d_out;

            for (int ic = 0; ic < in_ch; ic++)
            {
                dw_row[ic] += in_row[ic] * d_out;
            }
        }

        d_bias[oc] += bias_sum;
    }
}

static void pw_backward_input_kernel(
    float *d_output,
    float *weight,
    float *d_input,
    int length,
    int in_ch,
    int out_ch,
    int start_ic,
    int end_ic)
{
    for (int l = 0; l < length; l++)
    {
        float *dout_row = &d_output[l * out_ch];
        float *din_row = &d_input[l * in_ch];

        for (int oc = 0; oc < out_ch; oc++)
        {
            float d_out = dout_row[oc];
            float *w_row = &weight[oc * in_ch];

            for (int ic = start_ic; ic < end_ic; ic++)
            {
                din_row[ic] += w_row[ic] * d_out;
            }
        }
    }
}

/* ============================================================
 * DWConv backward kernels
 * ============================================================ */

static void dw_backward_weight_kernel(
    float *input,
    float *d_output,
    float *d_weight,
    float *d_bias,
    int length,
    int channels,
    int kernel,
    int stride,
    int start_ch,
    int end_ch)
{
    int out_len = (length + stride - 1) / stride;

    int pad_total =
        (out_len - 1) * stride + kernel - length;

    if (pad_total < 0)
    {
        pad_total = 0;
    }

    int pad_left = pad_total / 2;

    for (int ch = start_ch; ch < end_ch; ch++)
    {
        float *dw_row = &d_weight[ch * kernel];
        float bias_sum = 0.f;

        for (int l = 0; l < out_len; l++)
        {
            float d_out = d_output[l * channels + ch];

            bias_sum += d_out;

            int base = l * stride;

            for (int k = 0; k < kernel; k++)
            {
                int idx = base + k - pad_left;

                if (idx < 0 || idx >= length)
                {
                    continue;
                }

                dw_row[k] +=
                    input[idx * channels + ch] * d_out;
            }
        }

        d_bias[ch] += bias_sum;
    }
}

static void dw_backward_input_kernel(
    float *d_output,
    float *weight,
    float *d_input,
    int length,
    int channels,
    int kernel,
    int stride,
    int start_ch,
    int end_ch)
{
    int out_len = (length + stride - 1) / stride;

    int pad_total =
        (out_len - 1) * stride + kernel - length;

    if (pad_total < 0)
    {
        pad_total = 0;
    }

    int pad_left = pad_total / 2;

    for (int ch = start_ch; ch < end_ch; ch++)
    {
        float *w_row = &weight[ch * kernel];

        for (int l = 0; l < out_len; l++)
        {
            float d_out = d_output[l * channels + ch];

            int base = l * stride;

            for (int k = 0; k < kernel; k++)
            {
                int idx = base + k - pad_left;

                if (idx < 0 || idx >= length)
                {
                    continue;
                }

                d_input[idx * channels + ch] +=
                    w_row[k] * d_out;
            }
        }
    }
}

/* ============================================================
 * Worker tasks
 * ============================================================ */

static void pw_weight_worker(void *pv)
{
    pw_backward_weight_args_t *w =
        (pw_backward_weight_args_t *)pv;

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    pw_backward_weight_kernel(
        w->input,
        w->d_output,
        w->d_weight,
        w->d_bias,
        w->length,
        w->in_ch,
        w->out_ch,
        w->start_oc,
        w->end_oc);

#if ENABLE_PROFILE
    w->exec_us = esp_timer_get_time() - t0;
#endif

    xSemaphoreGive(w->semaphore);
    vTaskDelete(NULL);
}

static void pw_input_worker(void *pv)
{
    pw_backward_input_args_t *w =
        (pw_backward_input_args_t *)pv;

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    pw_backward_input_kernel(
        w->d_output,
        w->weight,
        w->d_input,
        w->length,
        w->in_ch,
        w->out_ch,
        w->start_ic,
        w->end_ic);

#if ENABLE_PROFILE
    w->exec_us = esp_timer_get_time() - t0;
#endif

    xSemaphoreGive(w->semaphore);
    vTaskDelete(NULL);
}

static void dw_weight_worker(void *pv)
{
    dw_backward_weight_args_t *w =
        (dw_backward_weight_args_t *)pv;

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    dw_backward_weight_kernel(
        w->input,
        w->d_output,
        w->d_weight,
        w->d_bias,
        w->length,
        w->channels,
        w->kernel,
        w->stride,
        w->start_ch,
        w->end_ch);

#if ENABLE_PROFILE
    w->exec_us = esp_timer_get_time() - t0;
#endif

    xSemaphoreGive(w->semaphore);
    vTaskDelete(NULL);
}

static void dw_input_worker(void *pv)
{
    dw_backward_input_args_t *w =
        (dw_backward_input_args_t *)pv;

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    dw_backward_input_kernel(
        w->d_output,
        w->weight,
        w->d_input,
        w->length,
        w->channels,
        w->kernel,
        w->stride,
        w->start_ch,
        w->end_ch);

#if ENABLE_PROFILE
    w->exec_us = esp_timer_get_time() - t0;
#endif

    xSemaphoreGive(w->semaphore);
    vTaskDelete(NULL);
}

/* ============================================================
 * PWConv backward - single core
 * ============================================================ */

backward_profile_t pw_conv1d_backward(
    float *input,
    float *d_output,
    float *weight,
    float *d_weight,
    float *d_bias,
    float *d_input,
    int length,
    int in_ch,
    int out_ch)
{
    backward_profile_t p = {0};

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    pw_backward_weight_kernel(
        input,
        d_output,
        d_weight,
        d_bias,
        length,
        in_ch,
        out_ch,
        0,
        out_ch);

#if ENABLE_PROFILE
    p.weight_us = esp_timer_get_time() - t0;

    uint64_t t1 = esp_timer_get_time();
#endif

    pw_backward_input_kernel(
        d_output,
        weight,
        d_input,
        length,
        in_ch,
        out_ch,
        0,
        in_ch);

#if ENABLE_PROFILE
    p.input_us = esp_timer_get_time() - t1;
    p.total_us = esp_timer_get_time() - t0;
#endif

    return p;
}

/* ============================================================
 * PWConv backward - multicore
 * ============================================================ */

backward_profile_t pw_conv1d_backward_multicore(
    float *input,
    float *d_output,
    float *weight,
    float *d_weight,
    float *d_bias,
    float *d_input,
    int length,
    int in_ch,
    int out_ch)
{
    backward_profile_t p = {0};

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    SemaphoreHandle_t sem =
        xSemaphoreCreateCounting(2, 0);

    BaseType_t core = xPortGetCoreID();

    int oc_split = out_ch / 2;

    pw_backward_weight_args_t w0 =
        {
            .input = input,
            .d_output = d_output,
            .d_weight = d_weight,
            .d_bias = d_bias,
            .length = length,
            .in_ch = in_ch,
            .out_ch = out_ch,
            .start_oc = 0,
            .end_oc = oc_split,
            .semaphore = sem,
            .exec_us = 0};

    pw_backward_weight_args_t w1 = w0;

    w1.start_oc = oc_split;
    w1.end_oc = out_ch;

    xTaskCreatePinnedToCore(
        pw_weight_worker,
        "pw_w1",
        CORE_TASK_STACK,
        &w1,
        uxTaskPriorityGet(NULL),
        NULL,
        (core + 1) % 2);

    xTaskCreatePinnedToCore(
        pw_weight_worker,
        "pw_w0",
        CORE_TASK_STACK,
        &w0,
        uxTaskPriorityGet(NULL),
        NULL,
        core);

    xSemaphoreTake(sem, portMAX_DELAY);
    xSemaphoreTake(sem, portMAX_DELAY);

#if ENABLE_PROFILE

    p.weight_us =
        esp_timer_get_time() - t0;

    p.core0_weight_us =
        w0.exec_us;

    p.core1_weight_us =
        w1.exec_us;

    uint64_t t1 = esp_timer_get_time();

#endif

    int ic_split = in_ch / 2;

    pw_backward_input_args_t i0 =
        {
            .d_output = d_output,
            .weight = weight,
            .d_input = d_input,
            .length = length,
            .in_ch = in_ch,
            .out_ch = out_ch,
            .start_ic = 0,
            .end_ic = ic_split,
            .semaphore = sem,
            .exec_us = 0};

    pw_backward_input_args_t i1 = i0;

    i1.start_ic = ic_split;
    i1.end_ic = in_ch;

    xTaskCreatePinnedToCore(
        pw_input_worker,
        "pw_i1",
        CORE_TASK_STACK,
        &i1,
        uxTaskPriorityGet(NULL),
        NULL,
        (core + 1) % 2);

    xTaskCreatePinnedToCore(
        pw_input_worker,
        "pw_i0",
        CORE_TASK_STACK,
        &i0,
        uxTaskPriorityGet(NULL),
        NULL,
        core);

    xSemaphoreTake(sem, portMAX_DELAY);
    xSemaphoreTake(sem, portMAX_DELAY);

#if ENABLE_PROFILE

    p.input_us =
        esp_timer_get_time() - t1;

    p.core0_input_us =
        i0.exec_us;

    p.core1_input_us =
        i1.exec_us;

#endif

    vSemaphoreDelete(sem);

#if ENABLE_PROFILE

    p.total_us =
        esp_timer_get_time() - t0;

    uint64_t input_parallel_us =
        (p.core0_input_us > p.core1_input_us)
            ? p.core0_input_us
            : p.core1_input_us;

    p.input_sync_us =
        p.input_us - input_parallel_us;

    uint64_t weight_parallel_us =
        (p.core0_weight_us > p.core1_weight_us)
            ? p.core0_weight_us
            : p.core1_weight_us;

    p.weight_sync_us =
        p.weight_us - weight_parallel_us;

#endif

    return p;
}

/* ============================================================
 * DWConv backward - single core
 * ============================================================ */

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
    int stride)
{
    backward_profile_t p = {0};

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    dw_backward_weight_kernel(
        input,
        d_output,
        d_weight,
        d_bias,
        length,
        channels,
        kernel,
        stride,
        0,
        channels);

#if ENABLE_PROFILE
    p.weight_us =
        esp_timer_get_time() - t0;

    uint64_t t1 =
        esp_timer_get_time();
#endif

    dw_backward_input_kernel(
        d_output,
        weight,
        d_input,
        length,
        channels,
        kernel,
        stride,
        0,
        channels);

#if ENABLE_PROFILE
    p.input_us =
        esp_timer_get_time() - t1;

    p.total_us =
        esp_timer_get_time() - t0;
#endif

    return p;
}

/* ============================================================
 * DWConv backward - multicore
 * ============================================================ */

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
    int stride)
{
    backward_profile_t p = {0};

#if ENABLE_PROFILE
    uint64_t t0 = esp_timer_get_time();
#endif

    SemaphoreHandle_t sem =
        xSemaphoreCreateCounting(2, 0);

    BaseType_t core = xPortGetCoreID();

    int ch_split = channels / 2;

    dw_backward_weight_args_t w0 =
        {
            .input = input,
            .d_output = d_output,
            .d_weight = d_weight,
            .d_bias = d_bias,
            .length = length,
            .channels = channels,
            .kernel = kernel,
            .stride = stride,
            .start_ch = 0,
            .end_ch = ch_split,
            .semaphore = sem,
            .exec_us = 0};

    dw_backward_weight_args_t w1 = w0;

    w1.start_ch = ch_split;
    w1.end_ch = channels;

    xTaskCreatePinnedToCore(
        dw_weight_worker,
        "dw_w1",
        CORE_TASK_STACK,
        &w1,
        uxTaskPriorityGet(NULL),
        NULL,
        (core + 1) % 2);

    xTaskCreatePinnedToCore(
        dw_weight_worker,
        "dw_w0",
        CORE_TASK_STACK,
        &w0,
        uxTaskPriorityGet(NULL),
        NULL,
        core);

    xSemaphoreTake(sem, portMAX_DELAY);
    xSemaphoreTake(sem, portMAX_DELAY);

#if ENABLE_PROFILE

    p.weight_us =
        esp_timer_get_time() - t0;

    p.core0_weight_us =
        w0.exec_us;

    p.core1_weight_us =
        w1.exec_us;

    uint64_t t1 =
        esp_timer_get_time();

#endif

    dw_backward_input_args_t i0 =
        {
            .d_output = d_output,
            .weight = weight,
            .d_input = d_input,
            .length = length,
            .channels = channels,
            .kernel = kernel,
            .stride = stride,
            .start_ch = 0,
            .end_ch = ch_split,
            .semaphore = sem,
            .exec_us = 0};

    dw_backward_input_args_t i1 = i0;

    i1.start_ch = ch_split;
    i1.end_ch = channels;

    xTaskCreatePinnedToCore(
        dw_input_worker,
        "dw_i1",
        CORE_TASK_STACK,
        &i1,
        uxTaskPriorityGet(NULL),
        NULL,
        (core + 1) % 2);

    xTaskCreatePinnedToCore(
        dw_input_worker,
        "dw_i0",
        CORE_TASK_STACK,
        &i0,
        uxTaskPriorityGet(NULL),
        NULL,
        core);

    xSemaphoreTake(sem, portMAX_DELAY);
    xSemaphoreTake(sem, portMAX_DELAY);

#if ENABLE_PROFILE

    p.input_us =
        esp_timer_get_time() - t1;

    p.core0_input_us =
        i0.exec_us;

    p.core1_input_us =
        i1.exec_us;

#endif

    vSemaphoreDelete(sem);

#if ENABLE_PROFILE

    p.total_us =
        esp_timer_get_time() - t0;

    uint64_t input_parallel_us =
        (p.core0_input_us > p.core1_input_us)
            ? p.core0_input_us
            : p.core1_input_us;

    p.input_sync_us =
        p.input_us - input_parallel_us;

    uint64_t weight_parallel_us =
        (p.core0_weight_us > p.core1_weight_us)
            ? p.core0_weight_us
            : p.core1_weight_us;

    p.weight_sync_us =
        p.weight_us - weight_parallel_us;

#endif

    return p;
}