#include "sww_dual.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <stdlib.h>

static const char *TAG = "sww_dual";

typedef enum {
    DUAL_OP_NONE = 0,
    DUAL_OP_DW_FWD, DUAL_OP_DW_BWD,
    DUAL_OP_PW_FWD, DUAL_OP_PW_BWD_W, DUAL_OP_PW_BWD_I,
} dual_op_t;

typedef struct {
    dual_op_t    op;
    int          start, end;           /* 通道范围: [start, end) */
    int          a, b, c;              /* 通用维度 (Ci/Co/C/K/len 等) */
    const float *p1, *p2, *p3;
    float       *o1, *o2;
    uint64_t     exec_us;              /* worker 自己写 */
} sww_dual_arg_t;

/* ---------- 全局 pool ---------- */
static SemaphoreHandle_t s_launch[2] = { NULL, NULL };
static SemaphoreHandle_t s_done[2]   = { NULL, NULL };
static TaskHandle_t      s_tasks[2]  = { NULL, NULL };
static sww_dual_arg_t    s_args[2]   = { 0 };
static volatile bool     s_ready     = false;

/* ---------- Kernels ---------- */
static void k_dw_fwd(sww_dual_arg_t *w)
{
    int C = w->a, K = w->b, out_len = w->c;
    for (int ch = w->start; ch < w->end; ch++) {
        const float *x = w->p1 + ch;
        const float *g = w->p2 + ch * K;
        float       *y = w->o1 + ch;
        for (int t = 0; t < out_len; t++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += x[(t + k) * C] * g[k];
            y[t * C] = s;
        }
    }
}

static void k_dw_bwd(sww_dual_arg_t *w)
{
    int C = w->a, K = w->b, out_len = w->c;
    for (int ch = w->start; ch < w->end; ch++) {
        const float *xi = w->p1 + ch;
        const float *dout = w->p2 + ch;
        const float *wg = w->p3 + ch * K;
        float       *di = w->o1 + ch;
        float       *dw = w->o2 + ch * K;
        for (int k = 0; k < K; k++) {
            float dw_sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                dw_sum += xi[(t + k) * C] * dout[t * C];
                di[(t + k) * C] += wg[k] * dout[t * C];
            }
            dw[k] = dw_sum;
        }
    }
}

static void k_pw_fwd(sww_dual_arg_t *w)
{
    int Ci = w->a, Co = w->b, out_len = w->c;
    const float *bias = w->p3;
    for (int oc = w->start; oc < w->end; oc++) {
        float b = bias ? bias[oc] : 0.0f;
        const float *g = w->p2 + oc * Ci;
        float       *y = w->o1 + oc;
        for (int t = 0; t < out_len; t++) {
            const float *x = w->p1 + t * Ci;
            float s = b;
            for (int ic = 0; ic < Ci; ic++) s += x[ic] * g[ic];
            y[t * Co] = s;
        }
    }
}

static void k_pw_bwd_w(sww_dual_arg_t *w)
{
    int Ci = w->a, Co = w->b, out_len = w->c;
    for (int oc = w->start; oc < w->end; oc++) {
        if (w->o2) {
            float b = 0.0f;
            for (int t = 0; t < out_len; t++) b += w->p2[t * Co + oc];
            w->o2[oc] = b;
        }
        float *dw = w->o1 + oc * Ci;
        for (int ic = 0; ic < Ci; ic++) {
            float s = 0.0f;
            for (int t = 0; t < out_len; t++)
                s += w->p2[t * Co + oc] * w->p1[t * Ci + ic];
            dw[ic] = s;
        }
    }
}

static void k_pw_bwd_i(sww_dual_arg_t *w)
{
    int Ci = w->a, Co = w->b, in_len = w->c;
    for (int t = 0; t < in_len; t++) {
        const float *do_row = w->p2 + t * Co;
        float       *di_row = w->o1 + t * Ci;
        for (int ic = w->start; ic < w->end; ic++) {
            float s = 0.0f;
            for (int oc = 0; oc < Co; oc++)
                s += do_row[oc] * w->p3[oc * Ci + ic];
            di_row[ic] = s;
        }
    }
}

/* ---------- Worker task ---------- */
static void dual_worker(void *pv)
{
    int id = (int)(intptr_t)pv;
    SemaphoreHandle_t launch = s_launch[id];
    SemaphoreHandle_t done   = s_done[id];

    while (1) {
        xSemaphoreTake(launch, portMAX_DELAY);

        sww_dual_arg_t *w = &s_args[id];
        uint64_t t0 = esp_timer_get_time();

        switch (w->op) {
        case DUAL_OP_DW_FWD:   k_dw_fwd(w);     break;
        case DUAL_OP_DW_BWD:   k_dw_bwd(w);     break;
        case DUAL_OP_PW_FWD:   k_pw_fwd(w);     break;
        case DUAL_OP_PW_BWD_W: k_pw_bwd_w(w);   break;
        case DUAL_OP_PW_BWD_I: k_pw_bwd_i(w);   break;
        default: break;
        }

        w->exec_us = esp_timer_get_time() - t0;
        xSemaphoreGive(done);
    }
}

/* ---------- Pool init ---------- */
esp_err_t sww_dual_init(void)
{
    if (s_ready) return ESP_OK;

    for (int i = 0; i < 2; i++) {
        s_launch[i] = xSemaphoreCreateBinary();
        s_done[i]   = xSemaphoreCreateBinary();
        if (!s_launch[i] || !s_done[i]) {
            ESP_LOGE(TAG, "sem[%d] create FAILED", i);
            return ESP_ERR_NO_MEM;
        }
    }

    BaseType_t cur = xPortGetCoreID();
    BaseType_t c0 = cur;
    BaseType_t c1 = (cur + 1) % 2;
    UBaseType_t prio = uxTaskPriorityGet(NULL);

    BaseType_t ok0 = xTaskCreatePinnedToCore(dual_worker, "dw0",
                     SWW_DUAL_TASK_STACK, (void*)0, prio, &s_tasks[0], c0);
    BaseType_t ok1 = xTaskCreatePinnedToCore(dual_worker, "dw1",
                     SWW_DUAL_TASK_STACK, (void*)1, prio, &s_tasks[1], c1);

    if (!ok0 || !ok1) {
        ESP_LOGE(TAG, "task create FAILED (ok0=%d ok1=%d)", ok0, ok1);
        return ESP_ERR_NO_MEM;
    }

    s_ready = true;
    ESP_LOGI(TAG, "pool ready: cores=(%d,%d), stack=%d words", c0, c1, SWW_DUAL_TASK_STACK);
    return ESP_OK;
}

void sww_dual_deinit(void)
{
    if (!s_ready) return;
    for (int i = 0; i < 2; i++) {
        if (s_tasks[i])  { vTaskDelete(s_tasks[i]);  s_tasks[i] = NULL; }
        if (s_launch[i]) { vSemaphoreDelete(s_launch[i]); s_launch[i] = NULL; }
        if (s_done[i])   { vSemaphoreDelete(s_done[i]);   s_done[i] = NULL; }
    }
    s_ready = false;
}

/* ---------- 通用 dispatch ---------- */
static inline void dual_call(dual_op_t op,
                             sww_dual_arg_t a0, sww_dual_arg_t a1,
                             uint64_t *c0_us, uint64_t *c1_us)
{
    if (c0_us) *c0_us = 0;
    if (c1_us) *c1_us = 0;

    /* lazy init — 第一次调用自动建 pool */
    if (!s_ready) {
        if (sww_dual_init() != ESP_OK) {
            ESP_LOGE(TAG, "lazy init FAILED");
            return;
        }
    }

    a0.op = op;  a0.exec_us = 0;
    a1.op = op;  a1.exec_us = 0;
    s_args[0] = a0;
    s_args[1] = a1;

    xSemaphoreGive(s_launch[0]);
    xSemaphoreGive(s_launch[1]);
    xSemaphoreTake(s_done[0], portMAX_DELAY);
    xSemaphoreTake(s_done[1], portMAX_DELAY);

    if (c0_us) *c0_us = s_args[0].exec_us;
    if (c1_us) *c1_us = s_args[1].exec_us;
}

/* ---------- Public API ---------- */

void sww_dual_dw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int C, int K,
    uint64_t *c0, uint64_t *c1)
{
    int split = C / 2;
    if (split < 1) {
        sww_dw_conv1d_forward(input, output, weight, in_len, out_len, C, K);
        return;
    }
    dual_call(DUAL_OP_DW_FWD,
        (sww_dual_arg_t){ .p1=input, .p2=weight, .o1=output,
                          .a=C, .b=K, .c=out_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=weight, .o1=output,
                          .a=C, .b=K, .c=out_len, .start=split, .end=C },
        c0, c1);
}

void sww_dual_dw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight,
    int in_len, int out_len, int C, int K,
    uint64_t *c0, uint64_t *c1)
{
    int split = C / 2;
    if (split < 1) {
        sww_dw_conv1d_backward(input, d_output, weight, d_input, d_weight,
                               in_len, out_len, C, K);
        return;
    }
    dual_call(DUAL_OP_DW_BWD,
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .p3=weight,
                          .o1=d_input, .o2=d_weight,
                          .a=C, .b=K, .c=out_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .p3=weight,
                          .o1=d_input, .o2=d_weight,
                          .a=C, .b=K, .c=out_len, .start=split, .end=C },
        c0, c1);
}

void sww_dual_pw_conv1d_forward(
    const float *input, float *output, const float *weight, const float *bias,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *c0, uint64_t *c1)
{
    int split = Co / 2;
    if (split < 1) {
        sww_pw_conv1d_forward(input, output, weight, bias, in_len, out_len, Ci, Co);
        return;
    }
    dual_call(DUAL_OP_PW_FWD,
        (sww_dual_arg_t){ .p1=input, .p2=weight, .p3=bias, .o1=output,
                          .a=Ci, .b=Co, .c=out_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=weight, .p3=bias, .o1=output,
                          .a=Ci, .b=Co, .c=out_len, .start=split, .end=Co },
        c0, c1);
}

void sww_dual_pw_conv1d_backward_weight(
    const float *input, const float *d_output, const float *weight,
    float *d_weight, float *d_bias,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *c0, uint64_t *c1)
{
    int split = Co / 2;
    if (split < 1) {
        sww_pw_conv1d_backward(input, d_output, NULL, NULL, d_weight, d_bias,
                               in_len, out_len, Ci, Co);
        return;
    }
    dual_call(DUAL_OP_PW_BWD_W,
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .o1=d_weight, .o2=d_bias,
                          .a=Ci, .b=Co, .c=out_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .o1=d_weight, .o2=d_bias,
                          .a=Ci, .b=Co, .c=out_len, .start=split, .end=Co },
        c0, c1);
}

void sww_dual_pw_conv1d_backward_input(
    const float *input, const float *d_output, const float *weight,
    float *d_input,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *c0, uint64_t *c1)
{
    int split = Ci / 2;
    if (split < 1) {
        sww_pw_conv1d_backward(input, d_output, weight, d_input, NULL, NULL,
                               in_len, out_len, Ci, Co);
        return;
    }
    dual_call(DUAL_OP_PW_BWD_I,
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .p3=weight, .o1=d_input,
                          .a=Ci, .b=Co, .c=in_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .p3=weight, .o1=d_input,
                          .a=Ci, .b=Co, .c=in_len, .start=split, .end=Ci },
        c0, c1);
}
