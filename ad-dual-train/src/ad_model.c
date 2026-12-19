/*
 * ad_model.c - FP32 Dense AutoEncoder training (forward, backward, Adam).
 * Activations are feature-major [C, B] so every Dense layer maps onto the
 * GEMMs in ad_gemm.c. Elementwise work is split by channel across both cores.
 */
#include "ad_model.h"
#include "ad_dual.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <math.h>
#include <string.h>

static const char *TAG = "ad_model";

static const int k_dims[AD_NUM_DENSE + 1] = {
    AD_INPUT_DIM, 128, 128, 128, 128, 8, 128, 128, 128, 128, AD_INPUT_DIM
};

ad_layer_t g_ad_layers[AD_NUM_DENSE];

static float  *s_params, *s_grads, *s_m, *s_v;
static size_t  s_nparams;
static int     s_adam_t;

static float *s_act[AD_NUM_DENSE];        /* s_act[i] = input of Dense i (s_act[0] unused) */
static float *s_xhat[AD_NUM_DENSE];       /* normalized pre-activation of BN layers */
static float *s_out;                      /* reconstruction [640, B] */
static float *s_gA, *s_gB;                /* backward ping-pong [640, B] */
static double s_chan_se[AD_INPUT_DIM];    /* per-channel squared error, summed in fixed order */

/* Elementwise passes smaller than this stay on one core */
#define EW_DUAL_MIN_ELEMS  4096

static float *alloc_psram(size_t n)
{
    float *p = (float *)heap_caps_aligned_alloc(16, n * sizeof(float), MALLOC_CAP_SPIRAM);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

static float *alloc_sram(size_t n)
{
    float *p = (float *)heap_caps_aligned_alloc(16, n * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

size_t ad_num_params(void) { return s_nparams; }
float *ad_params(void)     { return s_params; }
float *ad_grads(void)      { return s_grads; }

esp_err_t ad_model_init(void)
{
    s_nparams = 0;
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        int ci = k_dims[i], co = k_dims[i + 1];
        bool bn = (i != AD_NUM_DENSE - 1);
        s_nparams += (size_t)ci * co + co + (bn ? 2 * co : 0);
    }

    s_params = alloc_psram(s_nparams);
    s_grads  = alloc_psram(s_nparams);
    s_m      = alloc_psram(s_nparams);
    s_v      = alloc_psram(s_nparams);
    if (!s_params || !s_grads || !s_m || !s_v) goto oom;

    size_t off = 0;
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        ad_layer_t *L = &g_ad_layers[i];
        L->ci = k_dims[i];
        L->co = k_dims[i + 1];
        L->has_bn = (i != AD_NUM_DENSE - 1);
        L->w  = s_params + off; L->dw = s_grads + off; off += (size_t)L->ci * L->co;
        L->b  = s_params + off; L->db = s_grads + off; off += L->co;
        if (L->has_bn) {
            L->gamma = s_params + off; L->dgamma = s_grads + off; off += L->co;
            L->beta  = s_params + off; L->dbeta  = s_grads + off; off += L->co;
            L->rmean  = alloc_sram(L->co);
            L->rvar   = alloc_sram(L->co);
            L->invstd = alloc_sram(L->co);
            if (!L->rmean || !L->rvar || !L->invstd) goto oom;
            s_xhat[i] = alloc_psram((size_t)L->co * AD_MAX_BATCH);
            if (!s_xhat[i]) goto oom;
        }
        if (i > 0) {
            s_act[i] = alloc_psram((size_t)L->ci * AD_MAX_BATCH);
            if (!s_act[i]) goto oom;
        }
    }
    s_out = alloc_psram((size_t)AD_INPUT_DIM * AD_MAX_BATCH);
    s_gA  = alloc_psram((size_t)AD_INPUT_DIM * AD_MAX_BATCH);
    s_gB  = alloc_psram((size_t)AD_INPUT_DIM * AD_MAX_BATCH);
    if (!s_out || !s_gA || !s_gB) goto oom;

    ESP_LOGI(TAG, "params=%u (%.1f KB FP32), PSRAM free after alloc=%u KB",
             (unsigned)s_nparams, s_nparams * 4.0 / 1024.0,
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    return ESP_OK;

oom:
    ESP_LOGE(TAG, "allocation FAILED");
    ad_model_deinit();
    return ESP_ERR_NO_MEM;
}

void ad_model_deinit(void)
{
    heap_caps_free(s_params); heap_caps_free(s_grads);
    heap_caps_free(s_m);      heap_caps_free(s_v);
    s_params = s_grads = s_m = s_v = NULL;
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        ad_layer_t *L = &g_ad_layers[i];
        heap_caps_free(L->rmean); heap_caps_free(L->rvar); heap_caps_free(L->invstd);
        L->rmean = L->rvar = L->invstd = NULL;
        heap_caps_free(s_xhat[i]); s_xhat[i] = NULL;
        heap_caps_free(s_act[i]);  s_act[i] = NULL;
    }
    heap_caps_free(s_out); heap_caps_free(s_gA); heap_caps_free(s_gB);
    s_out = s_gA = s_gB = NULL;
}

static uint32_t s_rng;
static float rand_uniform(float limit)
{
    uint32_t x = s_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s_rng = x;
    return ((float)(x >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f) * limit;
}

void ad_model_reset(uint32_t seed)
{
    s_rng = seed ? seed : 1u;
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        ad_layer_t *L = &g_ad_layers[i];
        float lim = sqrtf(6.0f / (float)(L->ci + L->co));
        for (int k = 0; k < L->ci * L->co; k++) L->w[k] = rand_uniform(lim);
        memset(L->b, 0, L->co * sizeof(float));
        if (L->has_bn) {
            for (int c = 0; c < L->co; c++) {
                L->gamma[c] = 1.0f;
                L->beta[c]  = 0.0f;
                L->rmean[c] = 0.0f;
                L->rvar[c]  = 1.0f;
            }
        }
    }
    memset(s_grads, 0, s_nparams * sizeof(float));
    memset(s_m, 0, s_nparams * sizeof(float));
    memset(s_v, 0, s_nparams * sizeof(float));
    s_adam_t = 0;
}

/* ---------------- Forward ---------------- */

typedef struct {
    ad_layer_t  *L;
    float       *Y;        /* GEMM output, becomes xhat (BN) or reconstruction (last) */
    float       *A;        /* ReLU output */
    const float *X;        /* network input, for the loss */
    int          B;
    bool         training;
} fwd_ew_ctx_t;

static void fwd_bias_bn_relu(void *vc, int core, int s, int e)
{
    (void)core;
    fwd_ew_ctx_t *x = vc;
    ad_layer_t *L = x->L;
    int B = x->B;
    for (int c = s; c < e; c++) {
        float *y = x->Y + c * B;
        float bc = L->b[c];
        float mean, invstd;   /* applied to the bias-free GEMM output y */
        if (x->training) {
            /* Batch statistics: the Dense bias shifts the mean only and cancels in xhat */
            float sum = 0.0f;
            for (int t = 0; t < B; t++) sum += y[t];
            mean = sum / (float)B;
            float v = 0.0f;
            for (int t = 0; t < B; t++) { float d = y[t] - mean; v += d * d; }
            v /= (float)B;
            invstd = 1.0f / sqrtf(v + AD_BN_EPS);
            L->rmean[c] = AD_BN_MOMENTUM * L->rmean[c] + (1.0f - AD_BN_MOMENTUM) * (mean + bc);
            L->rvar[c]  = AD_BN_MOMENTUM * L->rvar[c]  + (1.0f - AD_BN_MOMENTUM) * v;
        } else {
            mean = L->rmean[c] - bc;
            invstd = 1.0f / sqrtf(L->rvar[c] + AD_BN_EPS);
        }
        L->invstd[c] = invstd;
        float g = L->gamma[c], be = L->beta[c];
        float *a = x->A + c * B;
        for (int t = 0; t < B; t++) {
            float xh = (y[t] - mean) * invstd;
            y[t] = xh;
            float o = g * xh + be;
            a[t] = o > 0.0f ? o : 0.0f;
        }
    }
}

/* Last layer: add bias and accumulate per-channel squared reconstruction error */
static void fwd_bias_loss(void *vc, int core, int s, int e)
{
    (void)core;
    fwd_ew_ctx_t *x = vc;
    int B = x->B;
    for (int c = s; c < e; c++) {
        float *y = x->Y + c * B;
        const float *in = x->X + c * B;
        float bc = x->L->b[c];
        float se = 0.0f;
        for (int t = 0; t < B; t++) {
            float v = y[t] + bc;
            y[t] = v;
            float d = v - in[t];
            se += d * d;
        }
        s_chan_se[c] = se;
    }
}

float ad_forward(const float *X, int B, bool training, ad_fwd_prof_t *prof)
{
    uint64_t t_start = esp_timer_get_time();

    for (int i = 0; i < AD_NUM_DENSE; i++) {
        ad_layer_t *L = &g_ad_layers[i];
        const float *in = (i == 0) ? X : s_act[i];
        float *dst = L->has_bn ? s_xhat[i] : s_out;
        uint64_t c0 = 0, c1 = 0;

        uint64_t t0 = esp_timer_get_time();
        ad_gemm_fwd(in, L->w, dst, L->ci, L->co, B, &c0, &c1);
        uint64_t t1 = esp_timer_get_time();
        fwd_ew_ctx_t ew = { .L = L, .Y = dst, .A = L->has_bn ? s_act[i + 1] : NULL,
                            .X = X, .B = B, .training = training };
        ad_parallel_for(L->has_bn ? fwd_bias_bn_relu : fwd_bias_loss, &ew, L->co, 1,
                        L->co * B >= EW_DUAL_MIN_ELEMS, NULL, NULL);
        uint64_t t2 = esp_timer_get_time();

        if (prof) {
            prof->gemm_us[i] = t1 - t0;
            prof->gemm_c0[i] = c0;
            prof->gemm_c1[i] = c1;
            prof->ew_us[i]   = t2 - t1;
        }
    }

    double se = 0.0;
    for (int c = 0; c < AD_INPUT_DIM; c++) se += s_chan_se[c];
    if (prof) prof->total_us = esp_timer_get_time() - t_start;
    return (float)(se / (double)(AD_INPUT_DIM * B));
}

/* ---------------- Backward ---------------- */

typedef struct {
    ad_layer_t  *L;
    float       *g;        /* incoming gradient [co, B], rewritten in place to dZ */
    const float *a;        /* ReLU output of this layer */
    const float *xh;       /* BN normalized input */
    const float *X;        /* network input (last layer only) */
    int          B;
} bwd_ew_ctx_t;

static void bwd_relu_bn_bias(void *vc, int core, int s, int e)
{
    (void)core;
    bwd_ew_ctx_t *x = vc;
    ad_layer_t *L = x->L;
    int B = x->B;
    float fb = (float)B;
    for (int c = s; c < e; c++) {
        float *gr = x->g + c * B;
        const float *ar = x->a + c * B;
        const float *xr = x->xh + c * B;
        float sdy = 0.0f, sdyx = 0.0f;
        for (int t = 0; t < B; t++) {
            float dy = ar[t] > 0.0f ? gr[t] : 0.0f;
            gr[t] = dy;
            sdy  += dy;
            sdyx += dy * xr[t];
        }
        L->dgamma[c] = sdyx;
        L->dbeta[c]  = sdy;
        float k = L->gamma[c] * L->invstd[c] / fb;
        float db = 0.0f;
        for (int t = 0; t < B; t++) {
            float dz = k * (fb * gr[t] - sdy - xr[t] * sdyx);
            gr[t] = dz;
            db += dz;
        }
        L->db[c] = db;
    }
}

/* Last layer: dL/dY = 2 (Y - X) / (640 B), plus its bias gradient */
static void bwd_loss_bias(void *vc, int core, int s, int e)
{
    (void)core;
    bwd_ew_ctx_t *x = vc;
    int B = x->B;
    float scale = 2.0f / (float)(AD_INPUT_DIM * B);
    for (int c = s; c < e; c++) {
        float *gr = x->g + c * B;
        const float *y = s_out + c * B;
        const float *in = x->X + c * B;
        float db = 0.0f;
        for (int t = 0; t < B; t++) {
            float d = scale * (y[t] - in[t]);
            gr[t] = d;
            db += d;
        }
        x->L->db[c] = db;
    }
}

void ad_backward(const float *X, int B, ad_bwd_prof_t *prof)
{
    uint64_t t_start = esp_timer_get_time();
    float *g = s_gA, *g_next = s_gB;

    for (int i = AD_NUM_DENSE - 1; i >= 0; i--) {
        ad_layer_t *L = &g_ad_layers[i];
        const float *in = (i == 0) ? X : s_act[i];

        uint64_t t0 = esp_timer_get_time();
        bwd_ew_ctx_t ew = { .L = L, .g = g, .a = L->has_bn ? s_act[i + 1] : NULL,
                            .xh = s_xhat[i], .X = X, .B = B };
        ad_parallel_for(L->has_bn ? bwd_relu_bn_bias : bwd_loss_bias, &ew, L->co, 1,
                        L->co * B >= EW_DUAL_MIN_ELEMS, NULL, NULL);
        uint64_t t1 = esp_timer_get_time();

        uint64_t w0 = 0, w1 = 0, x0 = 0, x1 = 0;
        ad_gemm_bwd_w(in, g, L->dw, L->ci, L->co, B, &w0, &w1);
        uint64_t t2 = esp_timer_get_time();
        if (i > 0) {
            ad_gemm_bwd_x(g, L->w, g_next, L->ci, L->co, B, &x0, &x1);
            float *tmp = g; g = g_next; g_next = tmp;
        }
        uint64_t t3 = esp_timer_get_time();

        if (prof) {
            prof->ew_us[i] = t1 - t0;
            prof->dw_us[i] = t2 - t1; prof->dw_c0[i] = w0; prof->dw_c1[i] = w1;
            prof->dx_us[i] = t3 - t2; prof->dx_c0[i] = x0; prof->dx_c1[i] = x1;
        }
    }
    if (prof) prof->total_us = esp_timer_get_time() - t_start;
}

/* ---------------- Adam ---------------- */

static float s_lr_t;

/* Bound by PSRAM bandwidth (4 reads + 3 writes per parameter), not by sqrt/div */
static void adam_range(void *vc, int core, int s, int e)
{
    (void)vc; (void)core;
    const float lr_t = s_lr_t;
    for (int k = s; k < e; k++) {
        float gk = s_grads[k];
        float m = AD_ADAM_B1 * s_m[k] + (1.0f - AD_ADAM_B1) * gk;
        float v = AD_ADAM_B2 * s_v[k] + (1.0f - AD_ADAM_B2) * gk * gk;
        s_m[k] = m;
        s_v[k] = v;
        s_params[k] -= lr_t * m / (sqrtf(v) + AD_ADAM_EPS);
    }
}

uint64_t ad_adam_step(void)
{
    uint64_t t0 = esp_timer_get_time();
    s_adam_t++;
    float b1t = 1.0f - powf(AD_ADAM_B1, (float)s_adam_t);
    float b2t = 1.0f - powf(AD_ADAM_B2, (float)s_adam_t);
    s_lr_t = AD_LR * sqrtf(b2t) / b1t;
    ad_parallel_for(adam_range, NULL, (int)s_nparams, 4, true, NULL, NULL);
    return esp_timer_get_time() - t0;
}
