/*
 * src/main.c - MLPerf Tiny Anomaly Detection (Dense AutoEncoder) on-device training benchmark
 * ==========================================================================================
 * 1. Finite-difference gradient check of the hand-written backward pass.
 * 2. For each batch size, trains the same model from the same seed on one core and on
 *    two cores, and reports per-layer timings, losses and single/dual speedups.
 * Data is synthetic low-rank "log-mel" vectors; kernel timing does not depend on values.
 */
#include <stdio.h>
#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "ad_config.h"
#include "ad_model.h"
#include "ad_dual.h"

static const char *TAG = "ad_train";

/* ---------- Synthetic data: x = mu + U z + noise, rank 6 ---------- */
#define SYN_RANK 6
static float *s_U;      /* [640, SYN_RANK] */
static float *s_mu;     /* [640] */
static float *s_batch;  /* [640, AD_MAX_BATCH] */
static float *s_val;    /* [640, AD_MAX_BATCH] */

static uint32_t rng_next(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float rng_uniform(uint32_t *s)
{
    return (float)(rng_next(s) >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

static void syn_init(void)
{
    uint32_t s = AD_SEED ^ 0xA5A5A5A5u;
    for (int c = 0; c < AD_INPUT_DIM; c++) {
        s_mu[c] = 2.0f * rng_uniform(&s);
        for (int r = 0; r < SYN_RANK; r++) s_U[c * SYN_RANK + r] = rng_uniform(&s) / sqrtf((float)SYN_RANK);
    }
}

static void syn_batch(float *X, int B, uint32_t key)
{
    uint32_t s = key * 2654435761u + 0x9E3779B9u;
    float z[SYN_RANK];
    for (int t = 0; t < B; t++) {
        for (int r = 0; r < SYN_RANK; r++) z[r] = 2.0f * rng_uniform(&s);
        for (int c = 0; c < AD_INPUT_DIM; c++) {
            const float *u = s_U + c * SYN_RANK;
            float v = s_mu[c] + 0.1f * rng_uniform(&s);
            for (int r = 0; r < SYN_RANK; r++) v += u[r] * z[r];
            X[c * B + t] = v;
        }
    }
}

/* ---------- Gradient check ---------- */
#if AD_GRAD_CHECK
static double loss_at(const float *X, int B)
{
    return (double)ad_forward(X, B, true, NULL);
}

static void grad_check(void)
{
    const int B = 32;
    const float h = 1e-3f;
    g_ad_use_dual = false;
    ad_model_reset(AD_SEED);
    syn_batch(s_batch, B, 777);

    ad_forward(s_batch, B, true, NULL);
    ad_backward(s_batch, B, NULL);

    ESP_LOGI(TAG, "----- Gradient check (B=%d, central diff h=%.0e) -----", B, (double)h);
    float worst = 0.0f;
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        ad_layer_t *L = &g_ad_layers[i];
        struct { const char *what; float *p; float *g; int n; } probes[2] = {
            { "W",     L->w,     L->dw,     L->ci * L->co },
            { "gamma", L->gamma, L->dgamma, L->has_bn ? L->co : 0 },
        };
        if (!L->has_bn) { probes[1].what = "bias"; probes[1].p = L->b; probes[1].g = L->db; probes[1].n = L->co; }
        for (int p = 0; p < 2; p++) {
            if (probes[p].n == 0) continue;
            int best = 0;
            for (int k = 1; k < probes[p].n; k++)
                if (fabsf(probes[p].g[k]) > fabsf(probes[p].g[best])) best = k;
            float analytic = probes[p].g[best];
            float orig = probes[p].p[best];
            probes[p].p[best] = orig + h; double lp = loss_at(s_batch, B);
            probes[p].p[best] = orig - h; double lm = loss_at(s_batch, B);
            probes[p].p[best] = orig;
            float numeric = (float)((lp - lm) / (2.0 * h));
            float denom = fmaxf(fmaxf(fabsf(analytic), fabsf(numeric)), 1e-8f);
            float rel = fabsf(analytic - numeric) / denom;
            if (rel > worst) worst = rel;
            ESP_LOGI(TAG, "D%d %-5s[%5d] analytic=% .6e numeric=% .6e rel_err=%.2e",
                     i, probes[p].what, best, (double)analytic, (double)numeric, (double)rel);
        }
    }
    ESP_LOGI(TAG, "Gradient check worst rel_err=%.2e -> %s", (double)worst,
             worst < 5e-2f ? "PASS" : "CHECK");
}
#endif

/* ---------- Benchmark ---------- */
typedef struct {
    double fwd_us, bwd_us, adam_us, step_us;   /* mean per step */
    float  final_train_loss, final_val_loss;
} run_result_t;

static ad_fwd_prof_t s_fsum;
static ad_bwd_prof_t s_bsum;

static void prof_add_fwd(const ad_fwd_prof_t *p)
{
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        s_fsum.gemm_us[i] += p->gemm_us[i]; s_fsum.gemm_c0[i] += p->gemm_c0[i];
        s_fsum.gemm_c1[i] += p->gemm_c1[i]; s_fsum.ew_us[i]   += p->ew_us[i];
    }
    s_fsum.total_us += p->total_us;
}

static void prof_add_bwd(const ad_bwd_prof_t *p)
{
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        s_bsum.ew_us[i] += p->ew_us[i];
        s_bsum.dw_us[i] += p->dw_us[i]; s_bsum.dw_c0[i] += p->dw_c0[i]; s_bsum.dw_c1[i] += p->dw_c1[i];
        s_bsum.dx_us[i] += p->dx_us[i]; s_bsum.dx_c0[i] += p->dx_c0[i]; s_bsum.dx_c1[i] += p->dx_c1[i];
    }
    s_bsum.total_us += p->total_us;
}

static double imbal(uint64_t wall, uint64_t c0, uint64_t c1)
{
    if (wall == 0 || (c0 == 0 && c1 == 0)) return 0.0;
    return fabs((double)c0 - (double)c1) / (double)wall * 100.0;
}

static void print_layer_table(int B, bool dual, int steps)
{
    double n = (double)steps;
    ESP_LOGI(TAG, "----- Mean Layer Timing (%s, B=%d, steps=%d) [us] -----",
             dual ? "DUAL CORE" : "SINGLE CORE", B, steps);
    ESP_LOGI(TAG, "%-3s %-9s %10s %10s %10s %7s %8s | %10s %7s %10s %7s %8s",
             "li", "shape", "F_gemm", "F_c0", "F_c1", "F_imb%", "F_ew",
             "B_dW", "dW_imb%", "B_dX", "dX_imb%", "B_ew");
    for (int i = 0; i < AD_NUM_DENSE; i++) {
        ad_layer_t *L = &g_ad_layers[i];
        char shape[16];
        snprintf(shape, sizeof(shape), "%dx%d", L->ci, L->co);
        ESP_LOGI(TAG, "D%-2d %-9s %10.1f %10.1f %10.1f %6.2f%% %8.1f | %10.1f %6.2f%% %10.1f %6.2f%% %8.1f",
                 i, shape,
                 s_fsum.gemm_us[i] / n, s_fsum.gemm_c0[i] / n, s_fsum.gemm_c1[i] / n,
                 imbal(s_fsum.gemm_us[i], s_fsum.gemm_c0[i], s_fsum.gemm_c1[i]),
                 s_fsum.ew_us[i] / n,
                 s_bsum.dw_us[i] / n, imbal(s_bsum.dw_us[i], s_bsum.dw_c0[i], s_bsum.dw_c1[i]),
                 s_bsum.dx_us[i] / n, imbal(s_bsum.dx_us[i], s_bsum.dx_c0[i], s_bsum.dx_c1[i]),
                 s_bsum.ew_us[i] / n);
    }
}

static run_result_t run_training(int B, bool dual)
{
    run_result_t r = {0};
    g_ad_use_dual = dual;
    ad_model_reset(AD_SEED);
    memset(&s_fsum, 0, sizeof(s_fsum));
    memset(&s_bsum, 0, sizeof(s_bsum));
    syn_batch(s_val, B, 0xFFFFu);

    uint64_t adam_sum = 0, step_sum = 0;
    int steps = 0;
    ad_fwd_prof_t fp;
    ad_bwd_prof_t bp;

    ESP_LOGI(TAG, "=== %s | %s GEMM | B=%d | %d epochs x %d batches | Adam lr=%.4f ===",
             dual ? "DUAL CORE" : "SINGLE CORE", g_ad_gemm_tiled ? "SRAM-tiled" : "baseline",
             B, AD_BENCH_EPOCHS, AD_BENCH_BATCHES, (double)AD_LR);

    for (int e = 0; e < AD_BENCH_EPOCHS; e++) {
        double loss_sum = 0.0;
        uint64_t ep_f = 0, ep_b = 0, ep_o = 0;
        for (int k = 0; k < AD_BENCH_BATCHES; k++) {
            syn_batch(s_batch, B, (uint32_t)k + 1u);

            uint64_t t0 = esp_timer_get_time();
            float loss = ad_forward(s_batch, B, true, &fp);
            ad_backward(s_batch, B, &bp);
            uint64_t adam_us = ad_adam_step();
            uint64_t t1 = esp_timer_get_time();

            loss_sum += loss;
            prof_add_fwd(&fp);
            prof_add_bwd(&bp);
            ep_f += fp.total_us; ep_b += bp.total_us; ep_o += adam_us;
            adam_sum += adam_us;
            step_sum += t1 - t0;
            steps++;
        }
        float val = ad_forward(s_val, B, false, NULL);
        r.final_train_loss = (float)(loss_sum / AD_BENCH_BATCHES);
        r.final_val_loss = val;
        ESP_LOGI(TAG, "Epoch %d/%d | train_mse=%.6f | val_mse=%.6f | fwd=%.2f ms bwd=%.2f ms adam=%.2f ms",
                 e + 1, AD_BENCH_EPOCHS, (double)r.final_train_loss, (double)val,
                 ep_f / 1000.0, ep_b / 1000.0, ep_o / 1000.0);
    }

    print_layer_table(B, dual, steps);
    r.fwd_us  = (double)s_fsum.total_us / steps;
    r.bwd_us  = (double)s_bsum.total_us / steps;
    r.adam_us = (double)adam_sum / steps;
    r.step_us = (double)step_sum / steps;
    ESP_LOGI(TAG, "Mean per step: fwd=%.1f us | bwd=%.1f us | F+B=%.1f us | adam=%.1f us | step=%.1f us",
             r.fwd_us, r.bwd_us, r.fwd_us + r.bwd_us, r.adam_us, r.step_us);
    return r;
}

void app_main(void)
{
    vTaskDelay(pdMS_TO_TICKS(500));
    ESP_LOGI(TAG, "MLPerf Tiny AD Dense AutoEncoder | FP32 | esp-dsp=%s | GEMM=%s",
             ad_dual_has_dsp() ? "yes" : "no", g_ad_gemm_tiled ? "SRAM-tiled" : "baseline");

    if (ad_model_init() != ESP_OK) return;
    s_U     = heap_caps_malloc(AD_INPUT_DIM * SYN_RANK * sizeof(float), MALLOC_CAP_SPIRAM);
    s_mu    = heap_caps_malloc(AD_INPUT_DIM * sizeof(float), MALLOC_CAP_SPIRAM);
    s_batch = heap_caps_aligned_alloc(16, (size_t)AD_INPUT_DIM * AD_MAX_BATCH * sizeof(float), MALLOC_CAP_SPIRAM);
    s_val   = heap_caps_aligned_alloc(16, (size_t)AD_INPUT_DIM * AD_MAX_BATCH * sizeof(float), MALLOC_CAP_SPIRAM);
    if (!s_U || !s_mu || !s_batch || !s_val) { ESP_LOGE(TAG, "data alloc FAIL"); return; }
    syn_init();

    if (ad_dual_init() != ESP_OK) { ESP_LOGE(TAG, "dual init FAIL"); return; }

#if AD_GRAD_CHECK
    grad_check();
#endif

    static const int batches[] = { 32, 64, 128 };
    const int nb = sizeof(batches) / sizeof(batches[0]);
    run_result_t single[3], dual[3];
    for (int i = 0; i < nb; i++) {
        single[i] = run_training(batches[i], false);
        dual[i]   = run_training(batches[i], true);
    }

    ESP_LOGI(TAG, "================ SUMMARY (mean per training step) ================");
    ESP_LOGI(TAG, "%4s | %21s | %21s | %21s | %21s | %s",
             "B", "Forward us (S->D, x)", "Backward us (S->D, x)", "F+B us (S->D, x)",
             "Step+Adam us (S->D, x)", "loss S==D");
    for (int i = 0; i < nb; i++) {
        run_result_t *s = &single[i], *d = &dual[i];
        ESP_LOGI(TAG, "%4d | %8.0f->%8.0f %4.2fx | %8.0f->%8.0f %4.2fx | %8.0f->%8.0f %4.2fx | %8.0f->%8.0f %4.2fx | %s (%.6f/%.6f)",
                 batches[i],
                 s->fwd_us, d->fwd_us, s->fwd_us / d->fwd_us,
                 s->bwd_us, d->bwd_us, s->bwd_us / d->bwd_us,
                 s->fwd_us + s->bwd_us, d->fwd_us + d->bwd_us,
                 (s->fwd_us + s->bwd_us) / (d->fwd_us + d->bwd_us),
                 s->step_us, d->step_us, s->step_us / d->step_us,
                 s->final_val_loss == d->final_val_loss ? "yes" : "NO",
                 (double)s->final_val_loss, (double)d->final_val_loss);
    }
    ESP_LOGI(TAG, "Benchmark done.");

    ad_dual_deinit();
    ad_model_deinit();
}
