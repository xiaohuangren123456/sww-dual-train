/*
 * src/main.c - DS-CNN Streaming Wakeword On-Device SGD Training
 * =============================================================
 * Supports single/dual-core switching (ENABLE_DUAL), adaptive MACs thresholding
 * (SWW_DUAL_ADAPTIVE), and optional Glorot Uniform random init (SWW_RAND_INIT).
 * Runs 10 epochs over ds_train with per-epoch index shuffling, gradient accumulation,
 * SGD weight updates, per-epoch ds_val evaluation, and pre/post ds_test evaluation.
 */

#include <stdio.h>
#include <math.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "driver/gpio.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "sww_config.h"
#include "sww_model_loader.h"
#include "sww_dataset_loader.h"
#include "sww_runtime.h"
#include "sww_ops.h"
#include "sww_model_forward.h"
#include "sww_model_backward.h"
#include "sww_optimizer.h"
#include "sww_dual.h"

static const char *TAG = "sww_train";

#if SWW_SRAM_STAGE
#define TRAIN_EPOCHS       1
#else
#define TRAIN_EPOCHS       10
#endif
#define TRAIN_ACCUM_STEPS  8
#if SWW_RAND_INIT
#define TRAIN_LR           0.02f
#else
#define TRAIN_LR           0.001f
#endif

#if SWW_RAND_INIT
static uint32_t s_rng_state = SWW_RAND_INIT_SEED;

static float rand_uniform(float limit)
{
    uint32_t x = s_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s_rng_state = x;
    float u = (float)(x >> 8) * (1.0f / 16777216.0f); /* [0, 1) */
    return (2.0f * u - 1.0f) * limit;
}

static void sww_random_init_model(void)
{
    s_rng_state = SWW_RAND_INIT_SEED;
    for (int li = 0; li < g_sww_model.num_layers; li++) {
        sww_layer_t *L = &g_sww_model.layers[li];
        switch (L->type) {
        case OP_DW: {
            float lim = sqrtf(3.0f / (float)L->p.dw.K);
            int n = L->p.dw.C * L->p.dw.K;
            for (int i = 0; i < n; i++) L->p.dw.weight[i] = rand_uniform(lim);
            break;
        }
        case OP_PW: {
            float lim = sqrtf(6.0f / (float)(L->p.pw.Ci + L->p.pw.Co));
            int n = L->p.pw.Ci * L->p.pw.Co;
            for (int i = 0; i < n; i++) L->p.pw.weight[i] = rand_uniform(lim);
            break;
        }
        case OP_BN: {
            for (int c = 0; c < L->p.bn.C; c++) {
                L->p.bn.gamma[c] = 1.0f;
                L->p.bn.beta[c]  = 0.0f;
                L->p.bn.mean[c]  = 0.0f;
                L->p.bn.var[c]   = 1.0f;
            }
            break;
        }
        case OP_FC: {
            float lim = sqrtf(6.0f / (float)(L->p.fc.Ci + L->p.fc.Co));
            int n = L->p.fc.Ci * L->p.fc.Co;
            for (int i = 0; i < n; i++) L->p.fc.weight[i] = rand_uniform(lim);
            for (int oc = 0; oc < L->p.fc.Co; oc++) L->p.fc.bias[oc] = 0.0f;
            break;
        }
        default:
            break;
        }
    }
}
#endif /* SWW_RAND_INIT */

static const char *layer_type_name(sww_layer_type_t type)
{
    switch (type) {
    case OP_DW:       return "DW";
    case OP_PW:       return "PW";
    case OP_BN:       return "BN";
    case OP_RELU:     return "ReLU";
    case OP_FC:       return "FC";
    case OP_SOFTMAX:  return "Softmax";
    default:          return "?";
    }
}

static int argmax3(const float *v)
{
    int idx = 0;
    if (v[1] > v[idx]) idx = 1;
    if (v[2] > v[idx]) idx = 2;
    return idx;
}

static void eval_dataset(const sww_dataset_t *ds, float *out_loss, float *out_acc, int *out_correct)
{
    int n = (int)ds->num_samples;
    double loss_sum = 0.0;
    int correct = 0;
    float logits[NUM_CLASSES];
    float dlogits[NUM_CLASSES];

    for (int i = 0; i < n; i++) {
        const float *sample = &ds->features[i * INPUT_LEN];
        int label = (int)ds->labels[i];
        sww_model_forward_run(sample, logits, false /* training */, NULL);
        if (argmax3(logits) == label) correct++;
        loss_sum += (double)sww_softmax_cross_entropy(logits, label, dlogits);
    }

    if (out_loss)    *out_loss = (n > 0) ? (float)(loss_sum / (double)n) : 0.0f;
    if (out_acc)     *out_acc  = (n > 0) ? (100.0f * (float)correct / (float)n) : 0.0f;
    if (out_correct) *out_correct = correct;
}

static void print_mean_layer_timing(const char *stage,
                                    const sww_layer_t *layers,
                                    int n_layers,
                                    const uint64_t *layer_sum,
                                    const uint64_t *core0_sum,
                                    const uint64_t *core1_sum,
                                    const int      *layer_idx,
                                    int count,
                                    uint64_t total_sum,
                                    int total_steps)
{
    double mean_total = (double)total_sum / (double)total_steps;
    ESP_LOGI(TAG, "----- %s Mean Layer Timing (%s, steps=%d, mean_total=%.2f us) -----",
             stage,
#if ENABLE_DUAL
             "DUAL CORE",
#else
             "SINGLE CORE",
#endif
             total_steps, mean_total);
    ESP_LOGI(TAG, "%-4s %-4s %-8s %-6s %11s %11s %11s %11s",
             "slot", "li", "type", "name", "mean_wall", "mean_c0", "mean_c1", "imbal_pct");
    ESP_LOGI(TAG, "---- ---- -------- ------ ----------- ----------- ----------- -----------");

    for (int i = 0; i < count && i < n_layers; i++) {
        int li = layer_idx[i];
        const sww_layer_t *L = &layers[li];
        double mw  = (double)layer_sum[i] / (double)total_steps;
        double mc0 = (double)core0_sum[i] / (double)total_steps;
        double mc1 = (double)core1_sum[i] / (double)total_steps;
        double imbal_pct = (mw > 0.0 && (core0_sum[i] > 0 || core1_sum[i] > 0))
                         ? (fabs(mc0 - mc1) / mw * 100.0)
                         : 0.0;
        ESP_LOGI(TAG, "%-4d %-4d %-8s %-6s %11.2f %11.2f %11.2f %10.2f%%",
                 i, li, layer_type_name(L->type), L->name,
                 mw, mc0, mc1, imbal_pct);
    }
    ESP_LOGI(TAG, "-------------------------------------------------------------------------------");
}

void app_main(void)
{
    if (sww_model_loader_init() != ESP_OK) { ESP_LOGE(TAG, "model FAIL"); return; }
#if SWW_RAND_INIT
    sww_random_init_model();
#endif
    if (sww_dataset_load_train() != ESP_OK) { ESP_LOGE(TAG, "train dataset FAIL"); goto clean_m; }
    if (sww_dataset_load_val() != ESP_OK)   { ESP_LOGE(TAG, "val dataset FAIL");   goto clean_d; }
    if (sww_dataset_load_test() != ESP_OK)  { ESP_LOGE(TAG, "test dataset FAIL");  goto clean_d; }
    if (sww_runtime_init(&g_sww_model) != ESP_OK) { ESP_LOGE(TAG, "runtime FAIL"); goto clean_d; }

#if ENABLE_DUAL
    if (sww_dual_init() != ESP_OK) {
        ESP_LOGE(TAG, "dual init FAILED");
    }
    ESP_LOGI(TAG, "=== DUAL CORE %d-EPOCH SGD TRAINING (RAND_INIT=%d, accum=%d, lr=%.4f) ===",
             TRAIN_EPOCHS, SWW_RAND_INIT, TRAIN_ACCUM_STEPS, TRAIN_LR);
#else
    ESP_LOGI(TAG, "=== SINGLE CORE %d-EPOCH SGD TRAINING (RAND_INIT=%d, accum=%d, lr=%.4f) ===",
             TRAIN_EPOCHS, SWW_RAND_INIT, TRAIN_ACCUM_STEPS, TRAIN_LR);
#endif

    size_t grad_bytes = g_sww_model.weights_total_bytes;
    size_t n_weights  = grad_bytes / sizeof(float);
    bool accum_in_sram = true;
    float *accum_grads = (float *)heap_caps_malloc(grad_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!accum_grads) {
        accum_in_sram = false;
        accum_grads = (float *)heap_caps_malloc(grad_bytes, MALLOC_CAP_SPIRAM);
    }
    if (!accum_grads) {
        ESP_LOGE(TAG, "accum_grads alloc FAIL (%u bytes)", (unsigned)grad_bytes);
        goto clean_dual;
    }
    ESP_LOGI(TAG, "accum_grads: %u floats (%u B) in %s",
             (unsigned)n_weights, (unsigned)grad_bytes,
             accum_in_sram ? "Internal SRAM" : "PSRAM");

    int N = g_sww_model.num_layers;
    int n_samples = (int)g_ds_train.num_samples;

    static sww_fwd_profile_t fwd_profile;
    static sww_bwd_profile_t bwd_profile;

    static uint64_t fwd_layer_sum[32];
    static uint64_t fwd_c0_sum[32];
    static uint64_t fwd_c1_sum[32];
    static int      fwd_layer_idx[32];
    int             fwd_count = 0;

    static uint64_t bwd_layer_sum[32];
    static uint64_t bwd_c0_sum[32];
    static uint64_t bwd_c1_sum[32];
    static int      bwd_layer_idx[32];
    int             bwd_count = 0;

    memset(fwd_layer_sum, 0, sizeof(fwd_layer_sum));
    memset(fwd_c0_sum,    0, sizeof(fwd_c0_sum));
    memset(fwd_c1_sum,    0, sizeof(fwd_c1_sum));
    memset(bwd_layer_sum, 0, sizeof(bwd_layer_sum));
    memset(bwd_c0_sum,    0, sizeof(bwd_c0_sum));
    memset(bwd_c1_sum,    0, sizeof(bwd_c1_sum));

    static uint64_t fwd_total_sum = 0;
    uint64_t bwd_total_sum = 0;
    uint64_t opt_total_sum = 0;

    int *train_indices = (int *)heap_caps_malloc((size_t)n_samples * sizeof(int),
                                                 MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!train_indices) {
        ESP_LOGE(TAG, "train_indices alloc FAIL");
        heap_caps_free(accum_grads);
        goto clean_dual;
    }
    for (int i = 0; i < n_samples; i++) train_indices[i] = i;
    uint32_t shuf_rng = SWW_RAND_INIT_SEED ^ 0x9E3779B9u;

#if SWW_ENERGY_EXP
    gpio_config_t io_conf = {
        .pin_bit_mask = (1ULL << SWW_ENERGY_TRIGGER_GPIO),
        .mode         = GPIO_MODE_OUTPUT,
        .pull_up_en   = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE,
    };
    gpio_config(&io_conf);
    gpio_set_level(SWW_ENERGY_TRIGGER_GPIO, 0);

    /* Silence all logs before baseline + active measurement window */
    esp_log_level_set("*", ESP_LOG_NONE);

    /* 2s idle baseline window for PPK2 (D0 = LOW) */
    vTaskDelay(pdMS_TO_TICKS(2000));

    /* Start marker: D0 = HIGH */
    gpio_set_level(SWW_ENERGY_TRIGGER_GPIO, 1);

    for (int epoch = 0; epoch < TRAIN_EPOCHS; epoch++) {
        int accum_count = 0;
        sww_optimizer_grads_zero(accum_grads, n_weights);

        /* Fisher-Yates epoch shuffle */
        for (int i = n_samples - 1; i > 0; i--) {
            shuf_rng ^= shuf_rng << 13;
            shuf_rng ^= shuf_rng >> 17;
            shuf_rng ^= shuf_rng << 5;
            int j = (int)(shuf_rng % (uint32_t)(i + 1));
            int tmp = train_indices[i];
            train_indices[i] = train_indices[j];
            train_indices[j] = tmp;
        }

        for (int step = 0; step < n_samples; step++) {
            int idx = train_indices[step];
            const float *sample = &g_ds_train.features[idx * INPUT_LEN];
            int label = (int)g_ds_train.labels[idx];

            float logits[NUM_CLASSES];
            sww_model_forward_run(sample, logits, false /* training */, NULL);

            float dlogits[NUM_CLASSES];
            (void)sww_softmax_cross_entropy(logits, label, dlogits);

            sww_model_backward_run(dlogits, false /* training */, NULL);

            const float *g = g_sww_model.gradients_psram;
            for (size_t k = 0; k < n_weights; k++) {
                accum_grads[k] += g[k];
            }
            accum_count++;

            if (accum_count == TRAIN_ACCUM_STEPS || step == n_samples - 1) {
                float lr_eff = TRAIN_LR / (float)accum_count;
                sww_optimizer_sgd_step(g_sww_model.weights_psram, accum_grads, n_weights, lr_eff);
                sww_optimizer_grads_zero(accum_grads, n_weights);
                accum_count = 0;
            }
        }
    }

    /* End marker: D0 = LOW */
    gpio_set_level(SWW_ENERGY_TRIGGER_GPIO, 0);
    vTaskDelay(pdMS_TO_TICKS(500));

    heap_caps_free(train_indices);
    heap_caps_free(accum_grads);
    goto clean_dual;
#else
    float pre_val_loss = 0.0f, pre_val_acc = 0.0f;
    int pre_val_ok = 0;
    eval_dataset(&g_ds_val, &pre_val_loss, &pre_val_acc, &pre_val_ok);
    ESP_LOGI(TAG, "Val  eval (pre-train) : val_loss=%.6f | val_acc=%6.2f%% (%2d/%u)",
             pre_val_loss, pre_val_acc, pre_val_ok, (unsigned)g_ds_val.num_samples);

    float pre_test_loss = 0.0f, pre_test_acc = 0.0f;
    int pre_test_ok = 0;
    eval_dataset(&g_ds_test, &pre_test_loss, &pre_test_acc, &pre_test_ok);
    ESP_LOGI(TAG, "Test eval (pre-train) : test_loss=%.6f | test_acc=%6.2f%% (%2d/%u)",
             pre_test_loss, pre_test_acc, pre_test_ok, (unsigned)g_ds_test.num_samples);

    uint64_t t_train_start = esp_timer_get_time();

    for (int epoch = 0; epoch < TRAIN_EPOCHS; epoch++) {
        double   loss_sum    = 0.0;
        int      correct     = 0;
        int      accum_count = 0;
        uint64_t ep_fwd_sum  = 0;
        uint64_t ep_bwd_sum  = 0;
        uint64_t ep_opt_sum  = 0;

        sww_optimizer_grads_zero(accum_grads, n_weights);

        /* Fisher-Yates epoch shuffle (excluded from epoch wall timing) */
        for (int i = n_samples - 1; i > 0; i--) {
            shuf_rng ^= shuf_rng << 13;
            shuf_rng ^= shuf_rng >> 17;
            shuf_rng ^= shuf_rng << 5;
            int j = (int)(shuf_rng % (uint32_t)(i + 1));
            int tmp = train_indices[i];
            train_indices[i] = train_indices[j];
            train_indices[j] = tmp;
        }

        uint64_t t_ep_start = esp_timer_get_time();

        for (int step = 0; step < n_samples; step++) {
            int idx = train_indices[step];
            const float *sample = &g_ds_train.features[idx * INPUT_LEN];
            int label = (int)g_ds_train.labels[idx];

            float logits[NUM_CLASSES];
            memset(&fwd_profile, 0, sizeof(fwd_profile));
            uint64_t fwd_us = sww_model_forward_run(sample, logits, false /* training */, &fwd_profile);

            if (argmax3(logits) == label) correct++;

            float dlogits[NUM_CLASSES];
            float loss = sww_softmax_cross_entropy(logits, label, dlogits);
            loss_sum += (double)loss;

            memset(&bwd_profile, 0, sizeof(bwd_profile));
            uint64_t bwd_us = sww_model_backward_run(dlogits, false /* training */, &bwd_profile);

#if !SWW_SRAM_STAGE
            uint64_t t_opt0 = esp_timer_get_time();
            const float *g = g_sww_model.gradients_psram;
            for (size_t k = 0; k < n_weights; k++) {
                accum_grads[k] += g[k];
            }
            accum_count++;

            if (accum_count == TRAIN_ACCUM_STEPS || step == n_samples - 1) {
                float lr_eff = TRAIN_LR / (float)accum_count;
                sww_optimizer_sgd_step(g_sww_model.weights_psram, accum_grads, n_weights, lr_eff);
                sww_optimizer_grads_zero(accum_grads, n_weights);
                accum_count = 0;
            }
            uint64_t opt_us = esp_timer_get_time() - t_opt0;
#else
            uint64_t opt_us = 0;
#endif

            ep_fwd_sum += fwd_us;
            ep_bwd_sum += bwd_us;
            ep_opt_sum += opt_us;

            if (epoch == 0 && step == 0) {
                fwd_count = fwd_profile.count;
                memcpy(fwd_layer_idx, fwd_profile.layer_idx, sizeof(fwd_layer_idx));
                bwd_count = bwd_profile.count;
                memcpy(bwd_layer_idx, bwd_profile.layer_idx, sizeof(bwd_layer_idx));
            }
            for (int i = 0; i < fwd_count; i++) {
                fwd_layer_sum[i] += fwd_profile.layer_us[i];
                fwd_c0_sum[i]    += fwd_profile.core0_us[i];
                fwd_c1_sum[i]    += fwd_profile.core1_us[i];
            }
            for (int i = 0; i < bwd_count; i++) {
                bwd_layer_sum[i] += bwd_profile.layer_us[i];
                bwd_c0_sum[i]    += bwd_profile.core0_us[i];
                bwd_c1_sum[i]    += bwd_profile.core1_us[i];
            }
        }

        uint64_t ep_wall_us = esp_timer_get_time() - t_ep_start;
        fwd_total_sum += ep_fwd_sum;
        bwd_total_sum += ep_bwd_sum;
        opt_total_sum += ep_opt_sum;

        float val_loss = 0.0f, val_acc = 0.0f;
        int val_ok = 0;
        eval_dataset(&g_ds_val, &val_loss, &val_acc, &val_ok);

        ESP_LOGI(TAG,
                 "Epoch %2d/%d | avg_loss=%.6f | acc=%6.2f%% (%3d/%d) | "
                 "val_loss=%.6f | val_acc=%6.2f%% (%2d/%u) | "
                 "wall=%.2f ms (fwd=%.2f ms, bwd=%.2f ms, opt=%.2f ms)",
                 epoch + 1, TRAIN_EPOCHS,
                 loss_sum / (double)n_samples,
                 100.0 * (double)correct / (double)n_samples, correct, n_samples,
                 val_loss, val_acc, val_ok, (unsigned)g_ds_val.num_samples,
                 (double)ep_wall_us / 1000.0,
                 (double)ep_fwd_sum / 1000.0,
                 (double)ep_bwd_sum / 1000.0,
                 (double)ep_opt_sum / 1000.0);
    }

    uint64_t t_train_us = esp_timer_get_time() - t_train_start;
    float post_test_loss = 0.0f, post_test_acc = 0.0f;
    int post_test_ok = 0;
    eval_dataset(&g_ds_test, &post_test_loss, &post_test_acc, &post_test_ok);
    ESP_LOGI(TAG, "Test eval (post-train): test_loss=%.6f | test_acc=%6.2f%% (%2d/%u)",
             post_test_loss, post_test_acc, post_test_ok, (unsigned)g_ds_test.num_samples);
    int total_steps = TRAIN_EPOCHS * n_samples;
    ESP_LOGI(TAG, "Training finished: %d epochs (%d steps), total_wall=%.2f ms, mean_opt=%.2f us/step",
             TRAIN_EPOCHS, total_steps, (double)t_train_us / 1000.0,
             (double)opt_total_sum / (double)total_steps);

    print_mean_layer_timing("FORWARD", g_sww_model.layers, N,
                            fwd_layer_sum, fwd_c0_sum, fwd_c1_sum,
                            fwd_layer_idx, fwd_count, fwd_total_sum, total_steps);
    print_mean_layer_timing("BACKWARD", g_sww_model.layers, N,
                            bwd_layer_sum, bwd_c0_sum, bwd_c1_sum,
                            bwd_layer_idx, bwd_count, bwd_total_sum, total_steps);

    heap_caps_free(train_indices);
    heap_caps_free(accum_grads);
#endif /* SWW_ENERGY_EXP */

clean_dual:
#if ENABLE_DUAL
    sww_dual_deinit();
#endif
    sww_runtime_deinit();
clean_d:
    sww_dataset_unload_all();
clean_m:
    sww_model_loader_deinit();
    ESP_LOGI(TAG, "Training done.");
}
