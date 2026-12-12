/*
 * src/main.c — DS-CNN Streaming Wakeword Training Prototype
 * =========================================================
 * 单核/双核可切换 (sww_config.h 里 ENABLE_DUAL 宏).
 * 跑一个样本: forward → softmax CE → backward → 打印 logits/loss/每层耗时.
 * Dual worker pool 自动 lazy-init (首次遇到 ENABLE_DUAL 的层时自动建).
 *
 * 编译: pio run -e sww          (ENABLE_DUAL=1 双核)
 *       # 改 sww_config.h ENABLE_DUAL=0 后重新 build → 单核
 */

#include <stdio.h>
#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_timer.h"

#include "sww_config.h"
#include "sww_model_loader.h"
#include "sww_dataset_loader.h"
#include "sww_runtime.h"
#include "sww_ops.h"
#include "sww_model_forward.h"
#include "sww_model_backward.h"
#include "sww_dual.h"

static const char *TAG = "sww_main";

/* 验证开关: 1 = dump 每层 weight gradient 统计量 (与 PC Keras 对照) */
#ifndef SWW_VERIFY
#define SWW_VERIFY  0
#endif

static void print_layer_timing(const char *stage,
                                const sww_layer_t *layers,
                                int n_layers,
                                const uint64_t *layer_us,
                                const uint64_t *core0_us,
                                const uint64_t *core1_us,
                                const int      *layer_idx,
                                int count,
                                uint64_t total_us)
{
    ESP_LOGI(TAG, "----- %s Layer Timing (%s, total=%llu us, %d layers) -----",
             stage,
#if ENABLE_DUAL
             "DUAL CORE",
#else
             "SINGLE CORE",
#endif
             (unsigned long long)total_us, count);
    ESP_LOGI(TAG, "%-4s %-4s %-8s %-6s %10s %10s %10s",
             "slot", "li", "type", "name", "wall_us", "core0_us", "core1_us");
    ESP_LOGI(TAG, "---- ---- -------- ------ ---------- ---------- ----------");
    for (int i = 0; i < count && i < n_layers; i++) {
        int li = layer_idx[i];   /* 该层在 forward graph 里的原始索引 */
        const sww_layer_t *L = &layers[li];
        const char *tname = "?";
        switch (L->type) {
        case OP_DW:       tname = "DW";       break;
        case OP_PW:       tname = "PW";       break;
        case OP_BN:       tname = "BN";       break;
        case OP_RELU:     tname = "ReLU";     break;
        case OP_DROPOUT:  tname = "Dropout";  break;
        case OP_FLATTEN:  tname = "Flat";     break;
        case OP_FC:       tname = "FC";       break;
        case OP_SOFTMAX:  tname = "Softmax";  break;
        default: tname = "?"; break;
        }
        ESP_LOGI(TAG, "%-4d %-4d %-8s %-6s %10llu %10llu %10llu",
                 i, li, tname, L->name,
                 (unsigned long long)layer_us[i],
                 (unsigned long long)core0_us[i],
                 (unsigned long long)core1_us[i]);
    }
    ESP_LOGI(TAG, "---------------------------------------------------");
}

void app_main(void)
{
    /* ---------- 初始化 ---------- */
    if (sww_model_loader_init() != ESP_OK) { ESP_LOGE(TAG, "model FAIL"); return; }
    if (sww_dataset_load_train() != ESP_OK) { ESP_LOGE(TAG, "dataset FAIL"); goto clean_m; }
    if (sww_runtime_init(&g_sww_model) != ESP_OK) { ESP_LOGE(TAG, "runtime FAIL"); goto clean_d; }

#if ENABLE_DUAL
    /* 显式建 worker pool — 可选, flow funcs 会 lazy-init,
     * 但显式 init 能提前检查 pinning/stack 是否够用, 避免第一次 forward 才崩 */
    if (sww_dual_init() != ESP_OK) {
        ESP_LOGE(TAG, "dual init FAILED — 退化成单核");
        /* 其实不用退, 因为 ENABLE_DUAL 编译时已经锁死, 这里只是给个错误提示 */
    }
    ESP_LOGI(TAG, "=== DUAL CORE MODE (ENABLE_DUAL=1) ===");
#else
    ESP_LOGI(TAG, "=== SINGLE CORE MODE (ENABLE_DUAL=0) ===");
#endif

    /* ---------- Forward (eval mode, BN running stats, Dropout identity) ---------- */
    static const int SAMPLE_IDX = 0;
    const float *sample = &g_ds_train.features[SAMPLE_IDX * INPUT_LEN];
    int label = (int)g_ds_train.labels[SAMPLE_IDX];

    float logits[NUM_CLASSES];
    sww_fwd_profile_t fwd_profile = {0};
    uint64_t fwd_us = sww_model_forward_run(sample, logits, false /* training */, &fwd_profile);

    /* ---------- Softmax CE → dlogits ---------- */
    float dlogits[NUM_CLASSES];
    float loss = sww_softmax_cross_entropy(logits, label, dlogits);

    ESP_LOGI(TAG, "sample[%d] label=%d, logits=[%.6f, %.6f, %.6f], loss=%.8f",
             SAMPLE_IDX, label,
             logits[0], logits[1], logits[2], loss);

    /* ---------- Backward ---------- */
    sww_bwd_profile_t bwd_profile = {0};
    uint64_t bwd_us = sww_model_backward_run(dlogits, false /* training */, &bwd_profile);

    ESP_LOGI(TAG, "Forward:  %llu us  (profile total=%llu)",
             (unsigned long long)fwd_us, (unsigned long long)fwd_profile.total_us);
    ESP_LOGI(TAG, "Backward: %llu us  (profile total=%llu)",
             (unsigned long long)bwd_us, (unsigned long long)bwd_profile.total_us);

    /* ---------- 每层耗时 ---------- */
    int N = g_sww_model.num_layers;
    print_layer_timing("FORWARD",  g_sww_model.layers, N,
                       fwd_profile.layer_us, fwd_profile.core0_us, fwd_profile.core1_us,
                       fwd_profile.layer_idx,
                       fwd_profile.count, fwd_profile.total_us);
    print_layer_timing("BACKWARD", g_sww_model.layers, N,
                       bwd_profile.layer_us, bwd_profile.core0_us, bwd_profile.core1_us,
                       bwd_profile.layer_idx,
                       bwd_profile.count, bwd_profile.total_us);

    /* ---------- Gradient verify (SWW_VERIFY=1 时启用) ---------- */
#if SWW_VERIFY
    ESP_LOGI(TAG, "==== GRADIENT VERIFY (与 PC Keras 对照) ====");
    /* 遍历所有 trainable weight, dump stats */
    for (int li = 0; li < N; li++) {
        const sww_layer_t *L = &g_sww_model.layers[li];
        switch (L->type) {
        case OP_FC: {
            float *w = g_sww_model.gradients_psram + (L->p.fc.weight - g_sww_model.weights_psram);
            float *b = g_sww_model.gradients_psram + (L->p.fc.bias   - g_sww_model.weights_psram);
            dump_stats("[FC]", "dWeight", w, L->p.fc.Ci * L->p.fc.Co);
            dump_stats("[FC]", "dBias",   b, L->p.fc.Co);
            break;
        }
        case OP_BN: {
            float *g = g_sww_model.gradients_psram + (L->p.bn.gamma - g_sww_model.weights_psram);
            float *bt= g_sww_model.gradients_psram + (L->p.bn.beta  - g_sww_model.weights_psram);
            char buf[32];
            snprintf(buf, sizeof(buf), "[BN %d]", li);
            dump_stats(buf, "dgamma", g,  L->p.bn.C);
            dump_stats(buf, "dbeta",  bt, L->p.bn.C);
            break;
        }
        case OP_PW: {
            float *w = g_sww_model.gradients_psram + (L->p.pw.weight - g_sww_model.weights_psram);
            char buf[32];
            snprintf(buf, sizeof(buf), "[PW %d]", li);
            dump_stats(buf, "dWeight", w, L->p.pw.Ci * L->p.pw.Co);
            break;
        }
        case OP_DW: {
            float *w = g_sww_model.gradients_psram + (L->p.dw.weight - g_sww_model.weights_psram);
            char buf[32];
            snprintf(buf, sizeof(buf), "[DW %d]", li);
            dump_stats(buf, "dWeight", w, L->p.dw.C * L->p.dw.K);
            break;
        }
        default: break;
        }
    }
#endif

#if ENABLE_DUAL
    sww_dual_deinit();
#endif
    sww_runtime_deinit();
clean_d:
    sww_dataset_unload_all();
clean_m:
    sww_model_loader_deinit();
    ESP_LOGI(TAG, "Done.");
}

/* ============================================================
 * dump_stats (SWW_VERIFY=1 时启用)
 * ============================================================ */
#if SWW_VERIFY
#include <zlib.h>  /* CRC32 */

static void dump_stats(const char *prefix, const char *name, const float *data, int n)
{
    if (n <= 0 || !data) return;
    float mn = data[0], mx = data[0], sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = data[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += v;
    }
    float mean = sum / (float)n;
    float vsum = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = data[i] - mean;
        vsum += d * d;
    }
    float std = sqrtf(vsum / (float)n);
    uint32_t crc = zlib_crc32(0L, (const Bytef*)data, n * sizeof(float));
    int k = n < 8 ? n : 8;
    ESP_LOGI(TAG,
        "  %s %-22s  n=%-7d  mean=% .6f  std=% .6f  min=% .6f  max=% .6f  CRC=%08lX",
        prefix, name, n, mean, std, mn, mx, (unsigned long)crc);
    printf("    first8=[");
    for (int i = 0; i < k; i++) printf("% .8f%s", data[i], i < k-1 ? ", " : "]\n");
}
#endif /* SWW_VERIFY */
