#include "sww_dual.h"
#include "sww_config.h"
#include "sww_layout.h"
#include "sww_ops_opt.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <stdlib.h>

#if __has_include("esp_dsp.h")
  #define SWW_HAS_ESP_DSP 1
  #include "esp_dsp.h"
#else
  #define SWW_HAS_ESP_DSP 0
#endif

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
#if SWW_USE_OPT_LAYOUT

static void k_dw_fwd(sww_dual_arg_t *w)
{
    int K = w->b, out_len = w->c;
    int T = out_len + K - 1;
    for (int ch = w->start; ch < w->end; ch++) {
        const float *x_c = w->p1 + ch * T;
        const float *w_c = w->p2 + ch * K;
        float       *y_c = w->o1 + ch * out_len;
        for (int t = 0; t < out_len; t++) {
            float sum;
            switch (K) {
            case 3:  sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2]; break;
            case 5:  sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2]
                         + x_c[t+3]*w_c[3] + x_c[t+4]*w_c[4]; break;
            case 10: sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2] + x_c[t+3]*w_c[3]
                         + x_c[t+4]*w_c[4] + x_c[t+5]*w_c[5] + x_c[t+6]*w_c[6] + x_c[t+7]*w_c[7]
                         + x_c[t+8]*w_c[8] + x_c[t+9]*w_c[9]; break;
            case 15: sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2] + x_c[t+3]*w_c[3]
                         + x_c[t+4]*w_c[4] + x_c[t+5]*w_c[5] + x_c[t+6]*w_c[6] + x_c[t+7]*w_c[7]
                         + x_c[t+8]*w_c[8] + x_c[t+9]*w_c[9] + x_c[t+10]*w_c[10] + x_c[t+11]*w_c[11]
                         + x_c[t+12]*w_c[12] + x_c[t+13]*w_c[13] + x_c[t+14]*w_c[14]; break;
            default: sum = 0.0f; for (int k = 0; k < K; k++) sum += x_c[t+k] * w_c[k]; break;
            }
            y_c[t] = sum;
        }
    }
}

static void k_dw_bwd(sww_dual_arg_t *w)
{
    int K = w->b, out_len = w->c;
    int T = out_len + K - 1;
    for (int ch = w->start; ch < w->end; ch++) {
        const float *xi   = w->p1 + ch * T;
        const float *dout = w->p2 + ch * out_len;
        const float *wg   = w->p3 + ch * K;
        float       *di   = w->o1 + ch * T;
        float       *dw   = w->o2 + ch * K;
        for (int k = 0; k < K; k++) {
            float dw_sum = 0.0f;
            float wv = wg[k];
            for (int t = 0; t < out_len; t++) {
                dw_sum += xi[t + k] * dout[t];
                di[t + k] += wv * dout[t];
            }
            dw[k] = dw_sum;
        }
    }
}

static void k_pw_fwd(sww_dual_arg_t *w)
{
    int Ci = w->a, out_len = w->c;
    int m = w->end - w->start;
#if SWW_HAS_ESP_DSP
    dspm_mult_f32_aes3(w->p2 + w->start * Ci, w->p1, w->o1 + w->start * out_len,
                       m, Ci, out_len);
#else
    for (int t = 0; t < out_len; t++) {
        for (int oc = w->start; oc < w->end; oc++) {
            const float *g = w->p2 + oc * Ci;
            float s = 0.0f;
            for (int ic = 0; ic < Ci; ic++) s += w->p1[ic * out_len + t] * g[ic];
            w->o1[oc * out_len + t] = s;
        }
    }
#endif
}

static void k_pw_bwd_w(sww_dual_arg_t *w)
{
    int Ci = w->a, out_len = w->c;
    int oc = w->start;
    for (; oc + 3 < w->end; oc += 4) {
        const float *do0 = w->p2 + (oc + 0) * out_len;
        const float *do1 = w->p2 + (oc + 1) * out_len;
        const float *do2 = w->p2 + (oc + 2) * out_len;
        const float *do3 = w->p2 + (oc + 3) * out_len;
        float *dw0 = w->o1 + (oc + 0) * Ci;
        float *dw1 = w->o1 + (oc + 1) * Ci;
        float *dw2 = w->o1 + (oc + 2) * Ci;
        float *dw3 = w->o1 + (oc + 3) * Ci;
        for (int ic = 0; ic < Ci; ic++) {
            const float *inp_row = w->p1 + ic * out_len;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int t = 0; t < out_len; t++) {
                float x = inp_row[t];
                s0 += do0[t] * x;
                s1 += do1[t] * x;
                s2 += do2[t] * x;
                s3 += do3[t] * x;
            }
            dw0[ic] = s0;
            dw1[ic] = s1;
            dw2[ic] = s2;
            dw3[ic] = s3;
        }
    }
    for (; oc < w->end; oc++) {
        const float *do_row = w->p2 + oc * out_len;
        float *dw = w->o1 + oc * Ci;
        for (int ic = 0; ic < Ci; ic++) {
            const float *inp_row = w->p1 + ic * out_len;
            float s = 0.0f;
            for (int t = 0; t < out_len; t++) s += do_row[t] * inp_row[t];
            dw[ic] = s;
        }
    }
}

static void k_pw_bwd_i(sww_dual_arg_t *w)
{
    int Ci = w->a, Co = w->b, in_len = w->c;
    for (int oc = 0; oc < Co; oc++) {
        const float *do_row = w->p2 + oc * in_len;
        const float *w_row  = w->p3 + oc * Ci;
        for (int ic = w->start; ic < w->end; ic++) {
            float wv = w_row[ic];
            float *di_row = w->o1 + ic * in_len;
            for (int t = 0; t < in_len; t++) {
                di_row[t] += wv * do_row[t];
            }
        }
    }
}

#else /* !SWW_USE_OPT_LAYOUT (baseline [T, C]) */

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
    for (int oc = w->start; oc < w->end; oc++) {
        const float *g = w->p2 + oc * Ci;
        float       *y = w->o1 + oc;
        for (int t = 0; t < out_len; t++) {
            const float *x = w->p1 + t * Ci;
            float s = 0.0f;
            for (int ic = 0; ic < Ci; ic++) s += x[ic] * g[ic];
            y[t * Co] = s;
        }
    }
}

static void k_pw_bwd_w(sww_dual_arg_t *w)
{
    int Ci = w->a, Co = w->b, out_len = w->c;
    for (int oc = w->start; oc < w->end; oc++) {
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

#endif /* SWW_USE_OPT_LAYOUT */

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
    long macs = (long)C * out_len * K;
    if (split < 1
#if SWW_DUAL_ADAPTIVE
        || macs < SWW_DW_FWD_DUAL_MIN_MACS
#endif
    ) {
        (void)in_len;
        sww_dual_arg_t single = { .p1=input, .p2=weight, .o1=output,
                                  .a=C, .b=K, .c=out_len, .start=0, .end=C };
        k_dw_fwd(&single);
        if (c0) *c0 = 0;
        if (c1) *c1 = 0;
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
    long macs = (long)C * out_len * K;
    if (split < 1
#if SWW_DUAL_ADAPTIVE
        || macs < SWW_DW_BWD_DUAL_MIN_MACS
#endif
    ) {
        (void)in_len;
        sww_dual_arg_t single = { .p1=input, .p2=d_output, .p3=weight,
                                  .o1=d_input, .o2=d_weight,
                                  .a=C, .b=K, .c=out_len, .start=0, .end=C };
        k_dw_bwd(&single);
        if (c0) *c0 = 0;
        if (c1) *c1 = 0;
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
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *c0, uint64_t *c1)
{
    int split = Co / 2;
    long macs = (long)Ci * Co * out_len;
    if (split < 1
#if SWW_DUAL_ADAPTIVE
        || macs < SWW_PW_FWD_DUAL_MIN_MACS
#endif
    ) {
        (void)in_len;
        sww_dual_arg_t single = { .p1=input, .p2=weight, .o1=output,
                                  .a=Ci, .b=Co, .c=out_len, .start=0, .end=Co };
        k_pw_fwd(&single);
        if (c0) *c0 = 0;
        if (c1) *c1 = 0;
        return;
    }
    dual_call(DUAL_OP_PW_FWD,
        (sww_dual_arg_t){ .p1=input, .p2=weight, .o1=output,
                          .a=Ci, .b=Co, .c=out_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=weight, .o1=output,
                          .a=Ci, .b=Co, .c=out_len, .start=split, .end=Co },
        c0, c1);
}

void sww_dual_pw_conv1d_backward_weight(
    const float *input, const float *d_output, const float *weight,
    float *d_weight,
    int in_len, int out_len, int Ci, int Co,
    uint64_t *c0, uint64_t *c1)
{
    int split = Co / 2;
    long macs = (long)Ci * Co * out_len;
    if (split < 1
#if SWW_DUAL_ADAPTIVE
        || macs < SWW_PW_BWD_DUAL_MIN_MACS
#endif
    ) {
        (void)in_len; (void)weight;
        sww_dual_arg_t single = { .p1=input, .p2=d_output, .o1=d_weight,
                                  .a=Ci, .b=Co, .c=out_len, .start=0, .end=Co };
        k_pw_bwd_w(&single);
        if (c0) *c0 = 0;
        if (c1) *c1 = 0;
        return;
    }
    dual_call(DUAL_OP_PW_BWD_W,
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .o1=d_weight,
                          .a=Ci, .b=Co, .c=out_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .o1=d_weight,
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
    long macs = (long)Ci * Co * out_len;
    if (split < 1
#if SWW_DUAL_ADAPTIVE
        || macs < SWW_PW_BWD_DUAL_MIN_MACS
#endif
    ) {
        (void)input; (void)out_len;
        sww_dual_arg_t single = { .p1=input, .p2=d_output, .p3=weight, .o1=d_input,
                                  .a=Ci, .b=Co, .c=in_len, .start=0, .end=Ci };
        k_pw_bwd_i(&single);
        if (c0) *c0 = 0;
        if (c1) *c1 = 0;
        return;
    }
    dual_call(DUAL_OP_PW_BWD_I,
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .p3=weight, .o1=d_input,
                          .a=Ci, .b=Co, .c=in_len, .start=0, .end=split },
        (sww_dual_arg_t){ .p1=input, .p2=d_output, .p3=weight, .o1=d_input,
                          .a=Ci, .b=Co, .c=in_len, .start=split, .end=Ci },
        c0, c1);
}
