/*
 * src/main.c - MLPerf Tiny Visual Wake Words (MobileNetV1-0.25, 96x96x3) on-device fine-tuning
 * ==========================================================================================
 * The "vwwdata" flash partition (pc/export_vww.py) holds the official pretrained vww_96.h5
 * weights, its BatchNorm moving statistics and real COCO val2017 images (uint8 96x96 RGB).
 * Batch size 1: every step is forward + backward + Adam on one image; BN stays frozen.
 * 1. Pretrained accuracy on the test images (compare with pc/pc_ref.txt).
 * 2. Finite-difference gradient check on a real image.
 * 3. Single vs dual core: timing and bit-exact equality over NN_BENCH_STEPS steps.
 * 4. Fine-tune NN_FT_EPOCHS epochs on the training images (dual core), test after each epoch.
 */
#include <stdio.h>
#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_partition.h"

#include "nn_config.h"
#include "nn_dual.h"
#include "vww_model.h"

static const char *TAG = "vww_train";

#define IMG_PIXELS (VWW_IN_H * VWW_IN_W)
#define IMG_BYTES  (IMG_PIXELS * VWW_IN_C)

typedef struct {
    char     magic[8];
    uint32_t n_params, n_bn, n_train, n_test;
} blob_hdr_t;

static const esp_partition_t *s_part;
static blob_hdr_t s_hdr;
static size_t     s_off_params, s_off_bn, s_off_labels, s_off_imgs;
static uint8_t   *s_labels;
static uint8_t   *s_u8;           /* one raw image */
static float     *s_img;          /* [3, 96*96] in [0,1] */
static uint32_t   s_rng = NN_SEED;

static uint32_t rng_next(void)
{
    uint32_t x = s_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    s_rng = x;
    return x;
}

static void mem_report(const char *when)
{
    ESP_LOGI(TAG, "[mem %s] internal free=%u KB (min %u KB) | PSRAM free=%u KB (min %u KB)",
             when,
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL) / 1024),
             (unsigned)(heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024),
             (unsigned)(heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM) / 1024));
}

/* ---------- Data ---------- */

static esp_err_t data_open(void)
{
    s_part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "vwwdata");
    if (!s_part) { ESP_LOGE(TAG, "vwwdata partition not found"); return ESP_FAIL; }
    ESP_ERROR_CHECK(esp_partition_read(s_part, 0, &s_hdr, sizeof(s_hdr)));
    if (memcmp(s_hdr.magic, "VWWDATA1", 8) != 0) {
        ESP_LOGE(TAG, "vwwdata: bad magic (flash pc/vww_data.bin to 0x210000)");
        return ESP_FAIL;
    }
    if (s_hdr.n_params != vww_num_params() || s_hdr.n_bn != vww_num_bn()) {
        ESP_LOGE(TAG, "vwwdata: params %u/%u, bn %u/%u mismatch", (unsigned)s_hdr.n_params,
                 (unsigned)vww_num_params(), (unsigned)s_hdr.n_bn, (unsigned)vww_num_bn());
        return ESP_FAIL;
    }
    int n = s_hdr.n_train + s_hdr.n_test;
    s_off_params = sizeof(s_hdr);
    s_off_bn     = s_off_params + (size_t)s_hdr.n_params * 4;
    s_off_labels = s_off_bn + (size_t)s_hdr.n_bn * 8;
    s_off_imgs   = s_off_labels + ((n + 3) & ~3);

    s_labels = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
    s_u8     = heap_caps_malloc(IMG_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    s_img    = heap_caps_aligned_alloc(16, IMG_BYTES * sizeof(float), MALLOC_CAP_SPIRAM);
    if (!s_labels || !s_u8 || !s_img) return ESP_ERR_NO_MEM;
    ESP_ERROR_CHECK(esp_partition_read(s_part, s_off_labels, s_labels, n));
    int pos_tr = 0, pos_te = 0;
    for (int i = 0; i < (int)s_hdr.n_train; i++) pos_tr += s_labels[i];
    for (int i = 0; i < (int)s_hdr.n_test; i++) pos_te += s_labels[s_hdr.n_train + i];
    ESP_LOGI(TAG, "vwwdata: %u params, %u BN ch, train=%u (person %d), test=%u (person %d)",
             (unsigned)s_hdr.n_params, (unsigned)s_hdr.n_bn, (unsigned)s_hdr.n_train, pos_tr,
             (unsigned)s_hdr.n_test, pos_te);
    return ESP_OK;
}

static void load_pretrained(void)
{
    ESP_ERROR_CHECK(esp_partition_read(s_part, s_off_params, vww_params(), (size_t)s_hdr.n_params * 4));
    float *bn = heap_caps_malloc((size_t)s_hdr.n_bn * 8, MALLOC_CAP_SPIRAM);
    ESP_ERROR_CHECK(esp_partition_read(s_part, s_off_bn, bn, (size_t)s_hdr.n_bn * 8));
    vww_set_bn(bn, bn + s_hdr.n_bn);
    heap_caps_free(bn);
    vww_adam_reset();
}

/* idx over [train | test]; HWC uint8 -> CHW float/255 */
static int load_image(int idx, bool hflip)
{
    ESP_ERROR_CHECK(esp_partition_read(s_part, s_off_imgs + (size_t)idx * IMG_BYTES, s_u8, IMG_BYTES));
    for (int y = 0; y < VWW_IN_H; y++)
        for (int x = 0; x < VWW_IN_W; x++) {
            const uint8_t *px = s_u8 + (y * VWW_IN_W + (hflip ? VWW_IN_W - 1 - x : x)) * 3;
            int o = y * VWW_IN_W + x;
            s_img[o]                  = px[0] * (1.0f / 255.0f);
            s_img[IMG_PIXELS + o]     = px[1] * (1.0f / 255.0f);
            s_img[2 * IMG_PIXELS + o] = px[2] * (1.0f / 255.0f);
        }
    return s_labels[idx];
}

/* ---------- Evaluation ---------- */

static float evaluate(int first, int n, int *correct, bool print_logits)
{
    double loss = 0.0;
    int ok = 0;
    for (int i = 0; i < n; i++) {
        int label = load_image(first + i, false);
        float lg[VWW_CLASSES];
        loss += vww_forward(s_img, label, lg, NULL);
        if ((lg[1] > lg[0] ? 1 : 0) == label) ok++;
        if (print_logits && i < 4)
            ESP_LOGI(TAG, "test[%d] label=%d logits=(%.6f, %.6f)", i, label, (double)lg[0], (double)lg[1]);
    }
    *correct = ok;
    return (float)(loss / n);
}

static void eval_test(const char *what)
{
    int ok;
    uint64_t t0 = esp_timer_get_time();
    float loss = evaluate(s_hdr.n_train, s_hdr.n_test, &ok, false);
    ESP_LOGI(TAG, "%s test: acc=%.2f%% (%d/%u) loss=%.5f | %.1f ms/img", what,
             100.0 * ok / s_hdr.n_test, ok, (unsigned)s_hdr.n_test, (double)loss,
             (esp_timer_get_time() - t0) / 1e3 / s_hdr.n_test);
}

/* ---------- Gradient check ---------- */
#if NN_GRAD_CHECK
static void grad_check(void)
{
    g_nn_use_dual = false;
    load_pretrained();
    int label = load_image(s_hdr.n_train, false);
    vww_forward(s_img, label, NULL, NULL);
    vww_backward(s_img, NULL);

    ESP_LOGI(TAG, "----- Gradient check (pretrained, real test[0], batch=1) -----");
    struct { const char *name; float *p; float *g; int n; } probes[] = {
        { "L0  conv1 W",  g_vww[0].w,      g_vww[0].dw,      g_vww[0].co * g_vww[0].ci * 9 },
        { "L1  dw W",     g_vww[1].w,      g_vww[1].dw,      g_vww[1].co * 9 },
        { "L2  pw W",     g_vww[2].w,      g_vww[2].dw,      g_vww[2].co * g_vww[2].ci },
        { "L5  dw(s2) W", g_vww[5].w,      g_vww[5].dw,      g_vww[5].co * 9 },
        { "L13 dw W",     g_vww[13].w,     g_vww[13].dw,     g_vww[13].co * 9 },
        { "L14 gamma",    g_vww[14].gamma, g_vww[14].dgamma, g_vww[14].co },
        { "L20 bias",     g_vww[20].b,     g_vww[20].db,     g_vww[20].co },
        { "L26 pw W",     g_vww[26].w,     g_vww[26].dw,     g_vww[26].co * g_vww[26].ci },
        { "FC  W",        vww_fc_w(),      vww_fc_dw(),      VWW_CLASSES * 256 },
    };
    static const float hs[3] = { 1e-2f, 1e-3f, 1e-4f };
    float worst = 0.0f;
    for (size_t p = 0; p < sizeof(probes) / sizeof(probes[0]); p++) {
        int best = 0;
        for (int k = 1; k < probes[p].n; k++)
            if (fabsf(probes[p].g[k]) > fabsf(probes[p].g[best])) best = k;
        float analytic = probes[p].g[best];
        float orig = probes[p].p[best];
        /* ReLU kinks bias large steps; report the best of three step sizes */
        float rel_h[3], numeric = 0.0f, rel = 1e30f;
        for (int q = 0; q < 3; q++) {
            probes[p].p[best] = orig + hs[q]; float lp = vww_forward(s_img, label, NULL, NULL);
            probes[p].p[best] = orig - hs[q]; float lm = vww_forward(s_img, label, NULL, NULL);
            probes[p].p[best] = orig;
            float num = (lp - lm) / (2.0f * hs[q]);
            float denom = fmaxf(fmaxf(fabsf(analytic), fabsf(num)), 1e-8f);
            rel_h[q] = fabsf(analytic - num) / denom;
            if (rel_h[q] < rel) { rel = rel_h[q]; numeric = num; }
        }
        if (rel > worst) worst = rel;
        ESP_LOGI(TAG, "%-13s[%5d] analytic=% .6e numeric=% .6e rel_err=%.2e (h=1e-2:%.1e 1e-3:%.1e 1e-4:%.1e)",
                 probes[p].name, best, (double)analytic, (double)numeric, (double)rel,
                 (double)rel_h[0], (double)rel_h[1], (double)rel_h[2]);
    }
    ESP_LOGI(TAG, "Gradient check worst rel_err=%.2e -> %s", (double)worst,
             worst < 5e-2f ? "PASS" : "CHECK");
}
#endif

/* ---------- Training ---------- */
typedef struct {
    double fwd_us, bwd_us, adam_us, step_us;
    float  last_loss;
} bench_t;

static vww_prof_t s_fsum, s_bsum;

static void prof_add(vww_prof_t *sum, const vww_prof_t *p)
{
    for (int i = 0; i <= VWW_NUM_CONV; i++) {
        sum->conv_us[i] += p->conv_us[i]; sum->ew_us[i] += p->ew_us[i];
    }
    sum->total_us += p->total_us;
}

static float train_step(int idx, bool hflip, bench_t *acc, vww_prof_t *fp, vww_prof_t *bp)
{
    int label = load_image(idx, hflip);
    uint64_t t0 = esp_timer_get_time();
    float loss = vww_forward(s_img, label, NULL, fp);
    vww_backward(s_img, bp);
    uint64_t adam_us = vww_adam_step();
    uint64_t t1 = esp_timer_get_time();
    if (acc) {
        acc->fwd_us += fp->total_us; acc->bwd_us += bp->total_us;
        acc->adam_us += adam_us; acc->step_us += t1 - t0;
    }
    return loss;
}

static void print_layer_table(bool dual, int steps)
{
    static const char *kname[] = { "conv", "dw", "pw" };
    double n = (double)steps;
    ESP_LOGI(TAG, "----- Mean Layer Timing (%s, batch=1, steps=%d) [us] -----",
             dual ? "DUAL CORE" : "SINGLE CORE", steps);
    ESP_LOGI(TAG, "%-3s %-4s %-16s %10s %8s | %10s %8s", "li", "kind", "in->out", "F_conv", "F_ew", "B_conv", "B_ew");
    for (int i = 0; i < VWW_NUM_CONV; i++) {
        vww_layer_t *L = &g_vww[i];
        char shape[24];
        snprintf(shape, sizeof(shape), "%dx%dx%d->%dx%d", L->in_h, L->in_w, L->ci, L->out_h, L->co);
        ESP_LOGI(TAG, "L%-2d %-4s %-16s %10.1f %8.1f | %10.1f %8.1f", i, kname[L->kind], shape,
                 s_fsum.conv_us[i] / n, s_fsum.ew_us[i] / n, s_bsum.conv_us[i] / n, s_bsum.ew_us[i] / n);
    }
}

/* Same pretrained start, same image order: timing and bit-exact single/dual comparison */
static bench_t bench(bool dual)
{
    bench_t r = {0};
    vww_prof_t fp, bp;
    g_nn_use_dual = dual;
    load_pretrained();
    vww_set_lr(NN_FT_LR);
    memset(&s_fsum, 0, sizeof(s_fsum));
    memset(&s_bsum, 0, sizeof(s_bsum));
    for (int s = 0; s < NN_BENCH_STEPS; s++) {
        r.last_loss = train_step(s, false, &r, &fp, &bp);
        prof_add(&s_fsum, &fp);
        prof_add(&s_bsum, &bp);
    }
    int ok;
    r.last_loss = evaluate(s_hdr.n_train, 16, &ok, false);   /* loss on 16 test images after the run */
    print_layer_table(dual, NN_BENCH_STEPS);
    r.fwd_us /= NN_BENCH_STEPS; r.bwd_us /= NN_BENCH_STEPS;
    r.adam_us /= NN_BENCH_STEPS; r.step_us /= NN_BENCH_STEPS;
    ESP_LOGI(TAG, "%s: fwd=%.1f ms bwd=%.1f ms adam=%.1f ms step=%.1f ms | eval16 loss=%.6f",
             dual ? "DUAL  " : "SINGLE", r.fwd_us / 1e3, r.bwd_us / 1e3, r.adam_us / 1e3,
             r.step_us / 1e3, (double)r.last_loss);
    return r;
}

static void finetune(void)
{
    int n = s_hdr.n_train;
    int *order = heap_caps_malloc(n * sizeof(int), MALLOC_CAP_SPIRAM);
    for (int i = 0; i < n; i++) order[i] = i;
    vww_prof_t fp, bp;

    g_nn_use_dual = true;
    load_pretrained();
    vww_set_lr(NN_FT_LR);
    s_rng = NN_SEED;
    ESP_LOGI(TAG, "=== Fine-tune: DUAL CORE | batch=1 | %d epochs x %d images | Adam lr=%.1e | hflip=%d | BN frozen ===",
             NN_FT_EPOCHS, n, (double)NN_FT_LR, NN_FT_HFLIP);
    for (int e = 0; e < NN_FT_EPOCHS; e++) {
        for (int i = n - 1; i > 0; i--) {
            int j = (int)(rng_next() % (uint32_t)(i + 1));
            int t = order[i]; order[i] = order[j]; order[j] = t;
        }
        bench_t acc = {0};
        double loss_sum = 0.0;
        int ok = 0;
        for (int i = 0; i < n; i++) {
            bool flip = NN_FT_HFLIP && (rng_next() & 1);
            float loss = train_step(order[i], flip, &acc, &fp, &bp);
            loss_sum += loss;
            if (loss < 0.69314718f) ok++;      /* p(true) > 0.5 before this step's update */
        }
        ESP_LOGI(TAG, "Epoch %d/%d | train_loss=%.5f train_acc(online)=%.1f%% | %.1f ms/step | epoch=%.1f s",
                 e + 1, NN_FT_EPOCHS, loss_sum / n, 100.0 * ok / n, acc.step_us / 1e3 / n, acc.step_us / 1e6);
        char what[24];
        snprintf(what, sizeof(what), "Epoch %d", e + 1);
        eval_test(what);
    }
    heap_caps_free(order);
}

void app_main(void)
{
    vTaskDelay(pdMS_TO_TICKS(500));
    ESP_LOGI(TAG, "MLPerf Tiny VWW MobileNetV1-0.25 96x96 | FP32 | batch=1 fine-tune | esp-dsp=%s | GEMM=%s",
             nn_dual_has_dsp() ? "yes" : "no", g_nn_gemm_tiled ? "SRAM-tiled" : "baseline");

    if (vww_model_init() != ESP_OK) return;
    if (data_open() != ESP_OK) return;
    if (nn_dual_init() != ESP_OK) { ESP_LOGE(TAG, "dual init FAIL"); return; }
    mem_report("after alloc");

    g_nn_use_dual = true;
    load_pretrained();
    int ok;
    float loss = evaluate(s_hdr.n_train, s_hdr.n_test, &ok, true);
    ESP_LOGI(TAG, "Pretrained test: acc=%.2f%% (%d/%u) loss=%.5f  (PC reference: pc/pc_ref.txt)",
             100.0 * ok / s_hdr.n_test, ok, (unsigned)s_hdr.n_test, (double)loss);
    loss = evaluate(0, s_hdr.n_train, &ok, false);
    ESP_LOGI(TAG, "Pretrained train: acc=%.2f%% (%d/%u) loss=%.5f",
             100.0 * ok / s_hdr.n_train, ok, (unsigned)s_hdr.n_train, (double)loss);

#if NN_GRAD_CHECK
    grad_check();
#endif

    bench_t s = bench(false);
    bench_t d = bench(true);
    ESP_LOGI(TAG, "================ SINGLE vs DUAL (batch=1, %d steps from pretrained) ================", NN_BENCH_STEPS);
    ESP_LOGI(TAG, "Forward  : %8.1f -> %8.1f ms  %.2fx", s.fwd_us / 1e3, d.fwd_us / 1e3, s.fwd_us / d.fwd_us);
    ESP_LOGI(TAG, "Backward : %8.1f -> %8.1f ms  %.2fx", s.bwd_us / 1e3, d.bwd_us / 1e3, s.bwd_us / d.bwd_us);
    ESP_LOGI(TAG, "Adam     : %8.1f -> %8.1f ms  %.2fx", s.adam_us / 1e3, d.adam_us / 1e3, s.adam_us / d.adam_us);
    ESP_LOGI(TAG, "Step     : %8.1f -> %8.1f ms  %.2fx", s.step_us / 1e3, d.step_us / 1e3, s.step_us / d.step_us);
    ESP_LOGI(TAG, "Result S==D: %s (%.6f / %.6f)", s.last_loss == d.last_loss ? "yes" : "NO",
             (double)s.last_loss, (double)d.last_loss);

    finetune();
    mem_report("end");
    ESP_LOGI(TAG, "Benchmark done.");

    nn_dual_deinit();
    vww_model_deinit();
}
