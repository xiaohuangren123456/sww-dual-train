/*
 * nn_gemm.c - Dense-layer GEMMs.
 *
 * Baseline: the PW Conv1D kernels of sww-dual-train with T replaced by the batch B.
 * Tiled:    C[m,k] = A[m,n] * Bm[n,k] with a column panel of Bm packed into a shared
 *           internal-SRAM buffer and row blocks of A packed into per-core SRAM buffers,
 *           then multiplied by dspm_mult_ex_f32_aes3. Packing performs any transpose,
 *           so dX = W^T dY and dW = dY X^T run as ordinary GEMMs.
 */
#include "nn_dual.h"
#include "nn_config.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include <string.h>

#if __has_include("esp_dsp.h")
  #define NN_HAS_ESP_DSP 1
  #include "esp_dsp.h"
#else
  #define NN_HAS_ESP_DSP 0
#endif

static const char *TAG = "nn_gemm";

bool g_nn_gemm_tiled = true;

/* ================= Baseline kernels (sww-dual-train) ================= */

typedef struct {
    int Ci, Co, B;
    const float *p1, *p2;
    float *o1;
} base_ctx_t;

/* p1 = X[Ci,B], p2 = W[Co,Ci], o1 = Y[Co,B]; rows [s,e) of Y */
static void base_fwd(void *vc, int core, int s, int e)
{
    (void)core;
    base_ctx_t *a = vc;
    int Ci = a->Ci, B = a->B;
#if NN_HAS_ESP_DSP
    dspm_mult_f32_aes3(a->p2 + s * Ci, a->p1, a->o1 + s * B, e - s, Ci, B);
#else
    for (int t = 0; t < B; t++)
        for (int oc = s; oc < e; oc++) {
            const float *g = a->p2 + oc * Ci;
            float acc = 0.0f;
            for (int ic = 0; ic < Ci; ic++) acc += a->p1[ic * B + t] * g[ic];
            a->o1[oc * B + t] = acc;
        }
#endif
}

/* p1 = X[Ci,B], p2 = dY[Co,B], o1 = dW[Co,Ci]; rows [s,e) of dW */
static void base_bwd_w(void *vc, int core, int s, int e)
{
    (void)core;
    base_ctx_t *a = vc;
    int Ci = a->Ci, B = a->B;
    int oc = s;
    for (; oc + 3 < e; oc += 4) {
        const float *do0 = a->p2 + (oc + 0) * B;
        const float *do1 = a->p2 + (oc + 1) * B;
        const float *do2 = a->p2 + (oc + 2) * B;
        const float *do3 = a->p2 + (oc + 3) * B;
        for (int ic = 0; ic < Ci; ic++) {
            const float *x = a->p1 + ic * B;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int t = 0; t < B; t++) {
                float v = x[t];
                s0 += do0[t] * v; s1 += do1[t] * v; s2 += do2[t] * v; s3 += do3[t] * v;
            }
            a->o1[(oc + 0) * Ci + ic] = s0;
            a->o1[(oc + 1) * Ci + ic] = s1;
            a->o1[(oc + 2) * Ci + ic] = s2;
            a->o1[(oc + 3) * Ci + ic] = s3;
        }
    }
    for (; oc < e; oc++) {
        const float *dy = a->p2 + oc * B;
        for (int ic = 0; ic < Ci; ic++) {
            const float *x = a->p1 + ic * B;
            float acc = 0.0f;
            for (int t = 0; t < B; t++) acc += dy[t] * x[t];
            a->o1[oc * Ci + ic] = acc;
        }
    }
}

/* p1 = dY[Co,B], p2 = W[Co,Ci], o1 = dX[Ci,B]; rows [s,e) of dX */
static void base_bwd_x(void *vc, int core, int s, int e)
{
    (void)core;
    base_ctx_t *a = vc;
    int Ci = a->Ci, Co = a->Co, B = a->B;
    memset(a->o1 + s * B, 0, (size_t)(e - s) * B * sizeof(float));
    for (int oc = 0; oc < Co; oc++) {
        const float *dy = a->p1 + oc * B;
        const float *w  = a->p2 + oc * Ci;
        for (int ic = s; ic < e; ic++) {
            float wv = w[ic];
            float *dx = a->o1 + ic * B;
            for (int t = 0; t < B; t++) dx[t] += wv * dy[t];
        }
    }
}

/* ================= SRAM-tiled GEMM ================= */

#define PANEL_TRY_KB   { 160, 128, 96, 64 }
#define ABLK_BYTES     (24 * 1024)

static float  *s_panel;
static int     s_panel_floats;
static float  *s_ablk[2];
static int     s_ablk_floats;

typedef struct {
    const float *A;   int a_trans;   /* a_trans: A given as AT[n, m] */
    const float *Bs;  int b_trans;   /* b_trans: Bm given as BT[k, n] */
    float *C;
    int m, n, k;
    int j0, kb, mb;
} tile_ctx_t;

/* Pack Bm[:, j0:j0+kb] into s_panel[n, kb]. Range is rows s (normal) or columns j (transposed). */
static void tile_pack_b(void *vc, int core, int s, int e)
{
    (void)core;
    tile_ctx_t *g = vc;
    int n = g->n, k = g->k, kb = g->kb, j0 = g->j0;
    if (!g->b_trans) {
        for (int r = s; r < e; r++)
            memcpy(s_panel + r * kb, g->Bs + (size_t)r * k + j0, (size_t)kb * sizeof(float));
    } else {
        for (int j = s; j < e; j++) {
            const float *src = g->Bs + (size_t)(j0 + j) * n;
            float *dst = s_panel + j;
            for (int r = 0; r < n; r++) dst[r * kb] = src[r];
        }
    }
}

/* C[s:e, j0:j0+kb] = A[s:e, :] * panel */
static void tile_mult(void *vc, int core, int s, int e)
{
    tile_ctx_t *g = vc;
    int n = g->n, m = g->m, k = g->k, kb = g->kb;
    float *ab = s_ablk[core];
    for (int r = s; r < e; r += g->mb) {
        int rows = (e - r < g->mb) ? (e - r) : g->mb;
        if (!g->a_trans) {
            memcpy(ab, g->A + (size_t)r * n, (size_t)rows * n * sizeof(float));
        } else {
            for (int c = 0; c < n; c++) {
                const float *src = g->A + (size_t)c * m + r;
                for (int i = 0; i < rows; i++) ab[i * n + c] = src[i];
            }
        }
        float *c_out = g->C + (size_t)r * k + g->j0;
#if NN_HAS_ESP_DSP
        dspm_mult_ex_f32_aes3(ab, s_panel, c_out, rows, n, kb, 0, 0, k - kb);
#else
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < kb; j++) {
                float acc = 0.0f;
                for (int c = 0; c < n; c++) acc += ab[i * n + c] * s_panel[c * kb + j];
                c_out[i * k + j] = acc;
            }
#endif
    }
}

/* Returns false (nothing computed) when an n-wide row does not fit the SRAM tiles */
static bool gemm_tiled(const float *A, int a_trans, const float *Bs, int b_trans, float *C,
                       int m, int n, int k, bool allow_dual, uint64_t *c0_us, uint64_t *c1_us)
{
    int kb = (s_panel_floats / n) & ~3;
    int mb = (s_ablk_floats / n) & ~3;
    if (kb > k) kb = k;
    if (mb > m) mb = m;
    if (kb < 4 || mb < 4) return false;

    uint64_t t0 = 0, t1 = 0;
    for (int j0 = 0; j0 < k; j0 += kb) {
        tile_ctx_t g = { .A = A, .a_trans = a_trans, .Bs = Bs, .b_trans = b_trans, .C = C,
                         .m = m, .n = n, .k = k, .j0 = j0,
                         .kb = (k - j0 < kb) ? (k - j0) : kb, .mb = mb };
        uint64_t p0, p1, q0, q1;
        nn_parallel_for(tile_pack_b, &g, b_trans ? g.kb : n, 1, allow_dual, &p0, &p1);
        nn_parallel_for(tile_mult, &g, m, 4, allow_dual, &q0, &q1);
        t0 += p0 + q0;
        t1 += p1 + q1;
    }
    if (c0_us) *c0_us = t0;
    if (c1_us) *c1_us = t1;
    return true;
}

esp_err_t nn_gemm_init(void)
{
    static const int try_kb[] = PANEL_TRY_KB;
    for (size_t i = 0; i < sizeof(try_kb) / sizeof(try_kb[0]) && !s_panel; i++) {
        s_panel = heap_caps_aligned_alloc(16, try_kb[i] * 1024, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        if (s_panel) s_panel_floats = try_kb[i] * 1024 / sizeof(float);
    }
    for (int c = 0; c < 2; c++)
        s_ablk[c] = heap_caps_aligned_alloc(16, ABLK_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_ablk_floats = ABLK_BYTES / sizeof(float);
    if (!s_panel || !s_ablk[0] || !s_ablk[1]) {
        ESP_LOGE(TAG, "SRAM tile alloc FAILED");
        return ESP_ERR_NO_MEM;
    }
    ESP_LOGI(TAG, "SRAM tiles: panel=%d KB, A-block=2x%d KB, internal free=%u KB",
             s_panel_floats * 4 / 1024, ABLK_BYTES / 1024,
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    return ESP_OK;
}

void nn_gemm_deinit(void)
{
    heap_caps_free(s_panel);
    heap_caps_free(s_ablk[0]);
    heap_caps_free(s_ablk[1]);
    s_panel = s_ablk[0] = s_ablk[1] = NULL;
}

/* ================= Public API ================= */

void nn_gemm_fwd(const float *X, const float *W, float *Y,
                 int Ci, int Co, int B, uint64_t *c0_us, uint64_t *c1_us)
{
    bool dual = (long)Ci * Co * B >= NN_FWD_DUAL_MIN_MACS || !NN_DUAL_ADAPTIVE;
    if (!g_nn_gemm_tiled || !gemm_tiled(W, 0, X, 0, Y, Co, Ci, B, dual, c0_us, c1_us)) {
        base_ctx_t a = { .Ci = Ci, .Co = Co, .B = B, .p1 = X, .p2 = W, .o1 = Y };
        nn_parallel_for(base_fwd, &a, Co, 1, dual, c0_us, c1_us);
    }
}

void nn_gemm_bwd_w(const float *X, const float *dY, float *dW,
                   int Ci, int Co, int B, uint64_t *c0_us, uint64_t *c1_us)
{
    bool dual = (long)Ci * Co * B >= NN_BWD_DUAL_MIN_MACS || !NN_DUAL_ADAPTIVE;
    if (!g_nn_gemm_tiled || !gemm_tiled(dY, 0, X, 1, dW, Co, B, Ci, dual, c0_us, c1_us)) {
        base_ctx_t a = { .Ci = Ci, .Co = Co, .B = B, .p1 = X, .p2 = dY, .o1 = dW };
        nn_parallel_for(base_bwd_w, &a, Co, 1, dual, c0_us, c1_us);
    }
}

void nn_gemm_bwd_x(const float *dY, const float *W, float *dX,
                   int Ci, int Co, int B, uint64_t *c0_us, uint64_t *c1_us)
{
    bool dual = (long)Ci * Co * B >= NN_BWD_DUAL_MIN_MACS || !NN_DUAL_ADAPTIVE;
    if (!g_nn_gemm_tiled || !gemm_tiled(W, 1, dY, 0, dX, Ci, Co, B, dual, c0_us, c1_us)) {
        base_ctx_t a = { .Ci = Ci, .Co = Co, .B = B, .p1 = dY, .p2 = W, .o1 = dX };
        nn_parallel_for(base_bwd_x, &a, Ci, 1, dual, c0_us, c1_us);
    }
}
