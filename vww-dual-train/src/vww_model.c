/*
 * vww_model.c - FP32 MobileNetV1 (alpha=0.25, 96x96x3) training with batch size 1.
 * Pointwise 1x1 convs run on the SRAM-tiled dual-core GEMM; 3x3 conv/depthwise and the
 * elementwise BN/ReLU passes are split by channel across the two cores.
 * BatchNorm uses frozen running statistics (batch size 1 has no meaningful batch stats).
 */
#include "vww_model.h"
#include "nn_dual.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <math.h>
#include <string.h>

static const char *TAG = "vww_model";

vww_layer_t g_vww[VWW_NUM_CONV];

static float  *s_params, *s_grads, *s_m, *s_v;
static size_t  s_nparams;
static int     s_adam_t;
static float  *s_fc_w, *s_fc_b, *s_fc_dw, *s_fc_db;
static float  *s_gA, *s_gB;
static int     s_gbuf_floats;
static float   s_pooled[256];
static float   s_probs[VWW_CLASSES];
static int     s_label;
static bool    s_calib;
static int     s_calib_n;

static int     s_last_c, s_last_hw;

size_t vww_num_params(void) { return s_nparams; }
float *vww_params(void)     { return s_params; }
float *vww_grads(void)      { return s_grads; }
float *vww_fc_w(void)       { return s_fc_w; }
float *vww_fc_dw(void)      { return s_fc_dw; }

static float *alloc_psram(size_t n)
{
    float *p = heap_caps_aligned_alloc(16, n * sizeof(float), MALLOC_CAP_SPIRAM);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

static float *alloc_sram(size_t n)
{
    float *p = heap_caps_aligned_alloc(16, n * sizeof(float), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (p) memset(p, 0, n * sizeof(float));
    return p;
}

static void set_geom(vww_layer_t *L, vww_kind_t kind, int ci, int co, int k, int s, int in_h, int in_w)
{
    L->kind = kind; L->ci = ci; L->co = co; L->k = k; L->stride = s;
    L->in_h = in_h; L->in_w = in_w;
    L->out_h = (in_h + s - 1) / s;
    L->out_w = (in_w + s - 1) / s;
    int ph = (L->out_h - 1) * s + k - in_h; if (ph < 0) ph = 0;
    int pw = (L->out_w - 1) * s + k - in_w; if (pw < 0) pw = 0;
    L->pad_t = ph / 2;
    L->pad_l = pw / 2;
}

static size_t weight_count(const vww_layer_t *L)
{
    switch (L->kind) {
    case K_CONV: return (size_t)L->co * L->ci * L->k * L->k;
    case K_DW:   return (size_t)L->co * L->k * L->k;
    default:     return (size_t)L->co * L->ci;
    }
}

esp_err_t vww_model_init(void)
{
    /* Geometry */
    static const int dw_stride[13] = { 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1 };
    static const int pw_out[13]    = { 16, 32, 32, 64, 64, 128, 128, 128, 128, 128, 128, 256, 256 };
    int h = VWW_IN_H, w = VWW_IN_W, c = 8;
    set_geom(&g_vww[0], K_CONV, VWW_IN_C, 8, 3, 2, h, w);
    h = g_vww[0].out_h; w = g_vww[0].out_w;
    for (int b = 0; b < 13; b++) {
        vww_layer_t *D = &g_vww[1 + 2 * b], *P = &g_vww[2 + 2 * b];
        set_geom(D, K_DW, c, c, 3, dw_stride[b], h, w);
        h = D->out_h; w = D->out_w;
        set_geom(P, K_PW, c, pw_out[b], 1, 1, h, w);
        c = pw_out[b];
    }
    s_last_c = c;
    s_last_hw = h * w;

    /* Parameter block */
    s_nparams = 0;
    for (int i = 0; i < VWW_NUM_CONV; i++) s_nparams += weight_count(&g_vww[i]) + 3 * g_vww[i].co;
    s_nparams += (size_t)VWW_CLASSES * s_last_c + VWW_CLASSES;

    s_params = alloc_psram(s_nparams);
    s_grads  = alloc_psram(s_nparams);
    s_m      = alloc_psram(s_nparams);
    s_v      = alloc_psram(s_nparams);
    if (!s_params || !s_grads || !s_m || !s_v) goto oom;

    size_t off = 0, act_floats = 0;
    s_gbuf_floats = 0;
    for (int i = 0; i < VWW_NUM_CONV; i++) {
        vww_layer_t *L = &g_vww[i];
        size_t nw = weight_count(L);
        L->w     = s_params + off; L->dw     = s_grads + off; off += nw;
        L->b     = s_params + off; L->db     = s_grads + off; off += L->co;
        L->gamma = s_params + off; L->dgamma = s_grads + off; off += L->co;
        L->beta  = s_params + off; L->dbeta  = s_grads + off; off += L->co;
        L->rmean  = alloc_sram(L->co);
        L->rvar   = alloc_sram(L->co);
        L->invstd = alloc_sram(L->co);
        L->cal_q  = alloc_psram(L->co);
        int out_n = L->co * L->out_h * L->out_w;
        int in_n  = L->ci * L->in_h * L->in_w;
        L->z = alloc_psram(out_n);
        L->a = alloc_psram(out_n);
        if (!L->rmean || !L->rvar || !L->invstd || !L->cal_q || !L->z || !L->a) goto oom;
        act_floats += 2 * (size_t)out_n;
        if (out_n > s_gbuf_floats) s_gbuf_floats = out_n;
        if (i > 0 && in_n > s_gbuf_floats) s_gbuf_floats = in_n;
    }
    s_fc_w = s_params + off; s_fc_dw = s_grads + off; off += (size_t)VWW_CLASSES * s_last_c;
    s_fc_b = s_params + off; s_fc_db = s_grads + off; off += VWW_CLASSES;

    s_gA = alloc_psram(s_gbuf_floats);
    s_gB = alloc_psram(s_gbuf_floats);
    if (!s_gA || !s_gB) goto oom;

    ESP_LOGI(TAG, "MobileNetV1-0.25: %d conv layers, params=%u (%.1f KB FP32)",
             VWW_NUM_CONV, (unsigned)s_nparams, s_nparams * 4.0 / 1024.0);
    ESP_LOGI(TAG, "PSRAM: params+grads+adam=%.1f KB, saved activations=%.1f KB, grad buffers=2x%.1f KB, free=%u KB",
             s_nparams * 16.0 / 1024.0, act_floats * 4.0 / 1024.0, s_gbuf_floats * 4.0 / 1024.0,
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024));
    return ESP_OK;

oom:
    ESP_LOGE(TAG, "allocation FAILED");
    vww_model_deinit();
    return ESP_ERR_NO_MEM;
}

void vww_model_deinit(void)
{
    heap_caps_free(s_params); heap_caps_free(s_grads);
    heap_caps_free(s_m);      heap_caps_free(s_v);
    s_params = s_grads = s_m = s_v = NULL;
    for (int i = 0; i < VWW_NUM_CONV; i++) {
        vww_layer_t *L = &g_vww[i];
        heap_caps_free(L->rmean); heap_caps_free(L->rvar); heap_caps_free(L->invstd);
        heap_caps_free(L->z);     heap_caps_free(L->a);     heap_caps_free(L->cal_q);
        L->rmean = L->rvar = L->invstd = L->z = L->a = L->cal_q = NULL;
    }
    heap_caps_free(s_gA); heap_caps_free(s_gB);
    s_gA = s_gB = NULL;
}

size_t vww_num_bn(void)
{
    size_t n = 0;
    for (int i = 0; i < VWW_NUM_CONV; i++) n += g_vww[i].co;
    return n;
}

void vww_set_bn(const float *mean, const float *var)
{
    for (int i = 0; i < VWW_NUM_CONV; i++) {
        vww_layer_t *L = &g_vww[i];
        memcpy(L->rmean, mean, L->co * sizeof(float));
        memcpy(L->rvar, var, L->co * sizeof(float));
        mean += L->co;
        var += L->co;
    }
}

void vww_adam_reset(void)
{
    memset(s_grads, 0, s_nparams * sizeof(float));
    memset(s_m, 0, s_nparams * sizeof(float));
    memset(s_v, 0, s_nparams * sizeof(float));
    s_adam_t = 0;
}

static float s_lr = NN_LR;
void vww_set_lr(float lr) { s_lr = lr; }

/* ---------------- Init ---------------- */

static uint32_t s_rng;
static float rand_u01(void)
{
    uint32_t x = s_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s_rng = x;
    return ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

static float rand_normal(void)
{
    float u1 = rand_u01(), u2 = rand_u01();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318531f * u2);
}

void vww_model_reset(uint32_t seed)
{
    s_rng = seed ? seed : 1u;
    for (int i = 0; i < VWW_NUM_CONV; i++) {
        vww_layer_t *L = &g_vww[i];
        int fan_in = (L->kind == K_DW) ? L->k * L->k : L->ci * L->k * L->k;
        float std = sqrtf(2.0f / (float)fan_in);
        size_t nw = weight_count(L);
        for (size_t k = 0; k < nw; k++) L->w[k] = std * rand_normal();
        for (int c = 0; c < L->co; c++) {
            L->b[c] = 0.0f; L->gamma[c] = 1.0f; L->beta[c] = 0.0f;
            L->rmean[c] = 0.0f; L->rvar[c] = 1.0f;
        }
    }
    float lim = sqrtf(6.0f / (float)(s_last_c + VWW_CLASSES));
    for (int k = 0; k < VWW_CLASSES * s_last_c; k++) s_fc_w[k] = (2.0f * rand_u01() - 1.0f) * lim;
    for (int j = 0; j < VWW_CLASSES; j++) s_fc_b[j] = 0.0f;
    vww_adam_reset();
}

/* ---------------- 3x3 spatial helpers (TF "same" padding) ---------------- */

/* Valid output index range [lo, hi] such that 0 <= o*s + kk - pad <= in-1 */
static inline void valid_range(int kk, int pad, int s, int in, int out, int *lo, int *hi)
{
    int a = pad - kk;
    *lo = (a <= 0) ? 0 : (a + s - 1) / s;
    int b = in - 1 + pad - kk;
    *hi = (b < 0) ? -1 : b / s;
    if (*hi > out - 1) *hi = out - 1;
}

/* out[oy,ox] += wv * in[oy*s+ky-pt, ox*s+kx-pl] */
static void plane_fwd(float *out, const float *in, float wv, const vww_layer_t *L, int ky, int kx)
{
    int s = L->stride, W = L->in_w, Wo = L->out_w;
    int y0, y1, x0, x1;
    valid_range(ky, L->pad_t, s, L->in_h, L->out_h, &y0, &y1);
    valid_range(kx, L->pad_l, s, L->in_w, L->out_w, &x0, &x1);
    for (int oy = y0; oy <= y1; oy++) {
        const float *ir = in + (oy * s + ky - L->pad_t) * W + kx - L->pad_l;
        float *orow = out + oy * Wo;
        if (s == 1) for (int ox = x0; ox <= x1; ox++) orow[ox] += wv * ir[ox];
        else        for (int ox = x0; ox <= x1; ox++) orow[ox] += wv * ir[ox * s];
    }
}

/* returns sum(dout * in) for this tap; din (may be NULL) += wv * dout */
static float plane_bwd(const float *dout, const float *in, float *din, float wv,
                       const vww_layer_t *L, int ky, int kx)
{
    int s = L->stride, W = L->in_w, Wo = L->out_w;
    int y0, y1, x0, x1;
    valid_range(ky, L->pad_t, s, L->in_h, L->out_h, &y0, &y1);
    valid_range(kx, L->pad_l, s, L->in_w, L->out_w, &x0, &x1);
    float acc = 0.0f;
    for (int oy = y0; oy <= y1; oy++) {
        int base = (oy * s + ky - L->pad_t) * W + kx - L->pad_l;
        const float *ir = in + base;
        const float *dr = dout + oy * Wo;
        if (din) {
            float *dir = din + base;
            for (int ox = x0; ox <= x1; ox++) {
                float d = dr[ox];
                acc += d * ir[ox * s];
                dir[ox * s] += wv * d;
            }
        } else {
            for (int ox = x0; ox <= x1; ox++) acc += dr[ox] * ir[ox * s];
        }
    }
    return acc;
}

/* ---------------- Forward ---------------- */

typedef struct {
    vww_layer_t *L;
    const float *in;
    float       *g, *g_next;    /* backward only */
} lctx_t;

static void conv_fwd_range(void *vc, int core, int s, int e)
{
    (void)core;
    lctx_t *x = vc;
    vww_layer_t *L = x->L;
    int hw_o = L->out_h * L->out_w, hw_i = L->in_h * L->in_w;
    for (int co = s; co < e; co++) {
        float *out = L->z + co * hw_o;
        for (int t = 0; t < hw_o; t++) out[t] = L->b[co];
        for (int ci = 0; ci < L->ci; ci++) {
            const float *wk = L->w + ((co * L->ci + ci) * 9);
            for (int k = 0; k < 9; k++) plane_fwd(out, x->in + ci * hw_i, wk[k], L, k / 3, k % 3);
        }
    }
}

static void dw_fwd_range(void *vc, int core, int s, int e)
{
    (void)core;
    lctx_t *x = vc;
    vww_layer_t *L = x->L;
    int hw_o = L->out_h * L->out_w, hw_i = L->in_h * L->in_w;
    for (int c = s; c < e; c++) {
        float *out = L->z + c * hw_o;
        for (int t = 0; t < hw_o; t++) out[t] = L->b[c];
        const float *wk = L->w + c * 9;
        for (int k = 0; k < 9; k++) plane_fwd(out, x->in + c * hw_i, wk[k], L, k / 3, k % 3);
    }
}

/* (PW bias) + BN + ReLU; in calibration mode BN stats are taken from this sample */
static void ew_fwd_range(void *vc, int core, int s, int e)
{
    (void)core;
    lctx_t *x = vc;
    vww_layer_t *L = x->L;
    int hw = L->out_h * L->out_w;
    for (int c = s; c < e; c++) {
        float *z = L->z + c * hw;
        float *a = L->a + c * hw;
        if (L->kind == K_PW) {
            float bc = L->b[c];
            for (int t = 0; t < hw; t++) z[t] += bc;
        }
        if (s_calib) {
            /* running pooled mean / second moment over the s_calib_n images seen so far */
            float sum = 0.0f, sq = 0.0f;
            for (int t = 0; t < hw; t++) { sum += z[t]; sq += z[t] * z[t]; }
            float n = (float)s_calib_n;
            float mean = (L->rmean[c] * n + sum / (float)hw) / (n + 1.0f);
            float q    = (L->cal_q[c] * n + sq / (float)hw) / (n + 1.0f);
            if (s_calib_n == 0) { mean = sum / (float)hw; q = sq / (float)hw; }
            L->rmean[c] = mean;
            L->cal_q[c] = q;
            float v = q - mean * mean;
            L->rvar[c] = v > 0.0f ? v : 0.0f;
        }
        float inv = 1.0f / sqrtf(L->rvar[c] + NN_BN_EPS);
        L->invstd[c] = inv;
        float scale = L->gamma[c] * inv;
        float shift = L->beta[c] - L->rmean[c] * scale;
        for (int t = 0; t < hw; t++) {
            float o = z[t] * scale + shift;
            a[t] = o > 0.0f ? o : 0.0f;
        }
    }
}

float vww_forward(const float *img, int label, float *logits, vww_prof_t *prof)
{
    uint64_t t_start = esp_timer_get_time();
    s_label = label;

    for (int i = 0; i < VWW_NUM_CONV; i++) {
        vww_layer_t *L = &g_vww[i];
        lctx_t x = { .L = L, .in = (i == 0) ? img : g_vww[i - 1].a };
        int hw_o = L->out_h * L->out_w;
        uint64_t c0 = 0, c1 = 0;
        uint64_t t0 = esp_timer_get_time();
        switch (L->kind) {
        case K_CONV:
            nn_parallel_for(conv_fwd_range, &x, L->co, 1, true, &c0, &c1);
            break;
        case K_DW:
            nn_parallel_for(dw_fwd_range, &x, L->co, 1,
                            (long)L->co * hw_o * 9 >= NN_FWD_DUAL_MIN_MACS, &c0, &c1);
            break;
        case K_PW:
            nn_gemm_fwd(x.in, L->w, L->z, L->ci, L->co, hw_o, &c0, &c1);
            break;
        }
        uint64_t t1 = esp_timer_get_time();
        nn_parallel_for(ew_fwd_range, &x, L->co, 1, L->co * hw_o >= 4096, NULL, NULL);
        uint64_t t2 = esp_timer_get_time();
        if (prof) {
            prof->conv_us[i] = t1 - t0; prof->conv_c0[i] = c0; prof->conv_c1[i] = c1;
            prof->ew_us[i] = t2 - t1;
        }
    }

    /* Global average pool + Dense + softmax cross-entropy */
    uint64_t t0 = esp_timer_get_time();
    const float *a = g_vww[VWW_NUM_CONV - 1].a;
    for (int c = 0; c < s_last_c; c++) {
        float sum = 0.0f;
        for (int p = 0; p < s_last_hw; p++) sum += a[c * s_last_hw + p];
        s_pooled[c] = sum / (float)s_last_hw;
    }
    float lg[VWW_CLASSES], mx = -1e30f;
    for (int j = 0; j < VWW_CLASSES; j++) {
        float acc = s_fc_b[j];
        for (int c = 0; c < s_last_c; c++) acc += s_fc_w[j * s_last_c + c] * s_pooled[c];
        lg[j] = acc;
        if (acc > mx) mx = acc;
    }
    float se = 0.0f;
    for (int j = 0; j < VWW_CLASSES; j++) { s_probs[j] = expf(lg[j] - mx); se += s_probs[j]; }
    for (int j = 0; j < VWW_CLASSES; j++) s_probs[j] /= se;
    if (logits) memcpy(logits, lg, sizeof(lg));
    float loss = -(lg[label] - mx) + logf(se);
    if (prof) {
        int i = VWW_NUM_CONV;
        prof->conv_us[i] = esp_timer_get_time() - t0; prof->conv_c0[i] = 0; prof->conv_c1[i] = 0;
        prof->ew_us[i] = 0;
        prof->total_us = esp_timer_get_time() - t_start;
    }
    return loss;
}

void vww_calibrate_bn(const float *imgs, int n)
{
    const size_t img_floats = (size_t)VWW_IN_C * VWW_IN_H * VWW_IN_W;
    s_calib = true;
    for (s_calib_n = 0; s_calib_n < n; s_calib_n++)
        vww_forward(imgs + s_calib_n * img_floats, 0, NULL, NULL);
    s_calib = false;
}

/* ---------------- Backward ---------------- */

/* g holds dL/da; rewritten in place to dL/dz. Frozen BN: dz = 1[a>0] * dA * gamma * invstd */
static void ew_bwd_range(void *vc, int core, int s, int e)
{
    (void)core;
    lctx_t *x = vc;
    vww_layer_t *L = x->L;
    int hw = L->out_h * L->out_w;
    for (int c = s; c < e; c++) {
        float *g = x->g + c * hw;
        const float *z = L->z + c * hw;
        const float *a = L->a + c * hw;
        float inv = L->invstd[c], mean = L->rmean[c];
        float scale = L->gamma[c] * inv;
        float dgam = 0.0f, dbet = 0.0f;
        for (int t = 0; t < hw; t++) {
            float dy = a[t] > 0.0f ? g[t] : 0.0f;
            dgam += dy * (z[t] - mean) * inv;
            dbet += dy;
            g[t] = dy * scale;
        }
        L->dgamma[c] = dgam;
        L->dbeta[c]  = dbet;
        L->db[c]     = dbet * scale;
    }
}

static void dw_bwd_range(void *vc, int core, int s, int e)
{
    (void)core;
    lctx_t *x = vc;
    vww_layer_t *L = x->L;
    int hw_o = L->out_h * L->out_w, hw_i = L->in_h * L->in_w;
    for (int c = s; c < e; c++) {
        const float *dout = x->g + c * hw_o;
        const float *in = x->in + c * hw_i;
        float *din = x->g_next ? x->g_next + c * hw_i : NULL;
        if (din) memset(din, 0, hw_i * sizeof(float));
        const float *wk = L->w + c * 9;
        for (int k = 0; k < 9; k++) L->dw[c * 9 + k] = plane_bwd(dout, in, din, wk[k], L, k / 3, k % 3);
    }
}

static void conv_bwd_range(void *vc, int core, int s, int e)
{
    (void)core;
    lctx_t *x = vc;
    vww_layer_t *L = x->L;
    int hw_o = L->out_h * L->out_w, hw_i = L->in_h * L->in_w;
    for (int co = s; co < e; co++) {
        const float *dout = x->g + co * hw_o;
        for (int ci = 0; ci < L->ci; ci++)
            for (int k = 0; k < 9; k++)
                L->dw[(co * L->ci + ci) * 9 + k] = plane_bwd(dout, x->in + ci * hw_i, NULL, 0.0f, L, k / 3, k % 3);
    }
}

void vww_backward(const float *img, vww_prof_t *prof)
{
    uint64_t t_start = esp_timer_get_time();
    float *g = s_gA, *g_next = s_gB;

    /* Softmax CE -> Dense -> global average pool */
    uint64_t t0 = esp_timer_get_time();
    float dl[VWW_CLASSES];
    for (int j = 0; j < VWW_CLASSES; j++) dl[j] = s_probs[j] - (j == s_label ? 1.0f : 0.0f);
    for (int j = 0; j < VWW_CLASSES; j++) {
        s_fc_db[j] = dl[j];
        for (int c = 0; c < s_last_c; c++) s_fc_dw[j * s_last_c + c] = dl[j] * s_pooled[c];
    }
    for (int c = 0; c < s_last_c; c++) {
        float d = 0.0f;
        for (int j = 0; j < VWW_CLASSES; j++) d += s_fc_w[j * s_last_c + c] * dl[j];
        d /= (float)s_last_hw;
        for (int p = 0; p < s_last_hw; p++) g[c * s_last_hw + p] = d;
    }
    if (prof) {
        prof->conv_us[VWW_NUM_CONV] = esp_timer_get_time() - t0;
        prof->ew_us[VWW_NUM_CONV] = 0;
    }

    for (int i = VWW_NUM_CONV - 1; i >= 0; i--) {
        vww_layer_t *L = &g_vww[i];
        int hw_o = L->out_h * L->out_w;
        lctx_t x = { .L = L, .in = (i == 0) ? img : g_vww[i - 1].a,
                     .g = g, .g_next = (i > 0) ? g_next : NULL };

        uint64_t t1 = esp_timer_get_time();
        nn_parallel_for(ew_bwd_range, &x, L->co, 1, L->co * hw_o >= 4096, NULL, NULL);
        uint64_t t2 = esp_timer_get_time();

        uint64_t c0 = 0, c1 = 0, d0 = 0, d1 = 0;
        switch (L->kind) {
        case K_PW:
            nn_gemm_bwd_w(x.in, g, L->dw, L->ci, L->co, hw_o, &c0, &c1);
            nn_gemm_bwd_x(g, L->w, g_next, L->ci, L->co, hw_o, &d0, &d1);
            break;
        case K_DW:
            nn_parallel_for(dw_bwd_range, &x, L->co, 1,
                            (long)L->co * hw_o * 9 >= NN_BWD_DUAL_MIN_MACS, &c0, &c1);
            break;
        case K_CONV:
            nn_parallel_for(conv_bwd_range, &x, L->co, 1, true, &c0, &c1);
            break;
        }
        uint64_t t3 = esp_timer_get_time();
        if (i > 0) { float *tmp = g; g = g_next; g_next = tmp; }

        if (prof) {
            prof->conv_us[i] = t3 - t2; prof->conv_c0[i] = c0 + d0; prof->conv_c1[i] = c1 + d1;
            prof->ew_us[i] = t2 - t1;
        }
    }
    if (prof) prof->total_us = esp_timer_get_time() - t_start;
}

/* ---------------- Adam ---------------- */

static float s_lr_t;

static void adam_range(void *vc, int core, int s, int e)
{
    (void)vc; (void)core;
    const float lr_t = s_lr_t;
    for (int k = s; k < e; k++) {
        float gk = s_grads[k];
        float m = NN_ADAM_B1 * s_m[k] + (1.0f - NN_ADAM_B1) * gk;
        float v = NN_ADAM_B2 * s_v[k] + (1.0f - NN_ADAM_B2) * gk * gk;
        s_m[k] = m;
        s_v[k] = v;
        s_params[k] -= lr_t * m / (sqrtf(v) + NN_ADAM_EPS);
    }
}

uint64_t vww_adam_step(void)
{
    uint64_t t0 = esp_timer_get_time();
    s_adam_t++;
    float b1t = 1.0f - powf(NN_ADAM_B1, (float)s_adam_t);
    float b2t = 1.0f - powf(NN_ADAM_B2, (float)s_adam_t);
    s_lr_t = s_lr * sqrtf(b2t) / b1t;
    nn_parallel_for(adam_range, NULL, (int)s_nparams, 4, true, NULL, NULL);
    return esp_timer_get_time() - t0;
}
