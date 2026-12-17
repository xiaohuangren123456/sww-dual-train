#include "sww_model_forward.h"
#include "sww_runtime.h"
#include "sww_ops.h"
#include "sww_layout.h"
#include "sww_dual.h"
#include "sww_config.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <math.h>
#include <string.h>

static const char *TAG = "sww_model_fwd";

/* Statistics helper: mean and population std */
typedef struct { float mean; float std; } stats_t;
static stats_t compute_stats(const float *data, int n)
{
    stats_t s = {0, 0};
    if (n <= 0) return s;
    float m = 0.0f;
    for (int i = 0; i < n; i++) m += data[i];
    m /= (float)n;
    float v = 0.0f;
    for (int i = 0; i < n; i++) {
        float d = data[i] - m;
        v += d * d;
    }
    v /= (float)n;
    s.mean = m;
    s.std  = sqrtf(v);
    return s;
}

/* Print layer output mean/std for PC verification */
void sww_model_forward_dump(int layer_idx, int n_elements, const char *label)
{
    (void)n_elements;
    sww_layer_t *l = &g_sww_model.layers[layer_idx];
#if SWW_DEBUG_OUTPUT_STATS
    stats_t s = compute_stats(l->rt.output, l->out_size);
    ESP_LOGI(TAG, "[%02d] %-8s out[%d]: mean=%.6f std=%.6f",
             layer_idx, label, l->out_size, s.mean, s.std);
#else
    ESP_LOGI(TAG, "[%02d] %-8s out_size=%d", layer_idx, label, l->out_size);
#endif
}

uint64_t sww_model_forward_run(
    const float *input, float *logits, bool training,
    sww_fwd_profile_t *profile)
{
    uint64_t t_start = esp_timer_get_time();
    int N = g_sww_model.num_layers;

    /* init pingpong + DW0 saved_input */
    sww_runtime_forward_start(input, INPUT_LEN);

    for (int li = 0; li < N; li++) {
        sww_layer_t *layer = &g_sww_model.layers[li];

        /* Layer input: sample for li=0, opposite ping-pong buffer for li>0 */
        float *fwd_input_src;
        if (li == 0) {
#if SWW_SRAM_STAGE
            memcpy(g_sww_runtime.sram_act_buf, layer->rt.input,
                   (size_t)layer->in_size * sizeof(float));
            fwd_input_src = g_sww_runtime.sram_act_buf;
#else
            /* sww_runtime_forward_start places [C, T] sample into layers[0].rt.input */
            fwd_input_src = layer->rt.input;
#endif
        } else {
            fwd_input_src = g_sww_runtime.ping_pong_which
                ? g_sww_runtime.ping_pong_A
                : g_sww_runtime.ping_pong_B;
            memcpy(layer->rt.input, fwd_input_src,
                   (size_t)layer->in_size * sizeof(float));
        }

#if SWW_SRAM_STAGE
        float *w_sram = g_sww_runtime.sram_w_buf;
        switch (layer->type) {
        case OP_DW:
            memcpy(w_sram, layer->p.dw.weight,
                   (size_t)layer->p.dw.C * layer->p.dw.K * sizeof(float));
            break;
        case OP_PW:
            memcpy(w_sram, layer->p.pw.weight,
                   (size_t)layer->p.pw.Ci * layer->p.pw.Co * sizeof(float));
            break;
        case OP_BN: {
            int C = layer->p.bn.C;
            size_t cbytes = (size_t)C * sizeof(float);
            memcpy(w_sram + 0 * C, layer->p.bn.gamma, cbytes);
            memcpy(w_sram + 1 * C, layer->p.bn.beta,  cbytes);
            memcpy(w_sram + 2 * C, layer->p.bn.mean,  cbytes);
            memcpy(w_sram + 3 * C, layer->p.bn.var,   cbytes);
            break;
        }
        case OP_FC: {
            int Ci = layer->p.fc.Ci, Co = layer->p.fc.Co;
            memcpy(w_sram, layer->p.fc.weight, (size_t)Ci * Co * sizeof(float));
            if (layer->p.fc.bias) {
                memcpy(w_sram + (size_t)Ci * Co, layer->p.fc.bias,
                       (size_t)Co * sizeof(float));
            }
            break;
        }
        default:
            break;
        }
#endif

#if !SWW_ENERGY_EXP
        uint64_t t0 = esp_timer_get_time();
#endif
        uint64_t c0 = 0, c1 = 0;

        switch (layer->type) {

        case OP_DW: {
#if SWW_SRAM_STAGE
            const float *dw_w = w_sram;
#else
            const float *dw_w = layer->p.dw.weight;
#endif
#if ENABLE_DUAL
            sww_dual_dw_conv1d_forward(
                fwd_input_src, layer->rt.output, dw_w,
                layer->in_len, layer->out_len,
                layer->p.dw.C, layer->p.dw.K, &c0, &c1);
#else
            sww_dw_conv1d_forward(
                fwd_input_src, layer->rt.output, dw_w,
                layer->in_len, layer->out_len,
                layer->p.dw.C, layer->p.dw.K);
#endif
            break;
        }

        case OP_PW: {
#if SWW_SRAM_STAGE
            const float *pw_w = w_sram;
#else
            const float *pw_w = layer->p.pw.weight;
#endif
#if ENABLE_DUAL
            sww_dual_pw_conv1d_forward(
                fwd_input_src, layer->rt.output,
                pw_w,
                layer->in_len, layer->out_len,
                layer->p.pw.Ci, layer->p.pw.Co, &c0, &c1);
#else
            sww_pw_conv1d_forward(
                fwd_input_src, layer->rt.output,
                pw_w,
                layer->in_len, layer->out_len,
                layer->p.pw.Ci, layer->p.pw.Co);
#endif
            break;
        }

        case OP_BN: {
#if SWW_SRAM_STAGE
            int C = layer->p.bn.C;
            sww_bn_forward(
                fwd_input_src, layer->rt.output,
                w_sram + 0 * C, w_sram + 1 * C,
                w_sram + 2 * C, w_sram + 3 * C,
                w_sram + 4 * C,
                BN_EPSILON,
                layer->out_len,
                C);
#else
            sww_bn_forward(
                fwd_input_src, layer->rt.output,
                layer->p.bn.gamma, layer->p.bn.beta,
                layer->p.bn.mean, layer->p.bn.var,
                layer->rt.bn_invstd,
                BN_EPSILON,
                layer->out_len,
                layer->p.bn.C);
#endif
            break;
        }

        case OP_RELU:
            sww_relu_forward(fwd_input_src, layer->rt.output, layer->out_size);
            break;

        case OP_FC: {
#if SWW_SRAM_STAGE
            int Ci = layer->p.fc.Ci, Co = layer->p.fc.Co;
            const float *fc_w = w_sram;
            const float *fc_b = layer->p.fc.bias ? (w_sram + (size_t)Ci * Co) : NULL;
            sww_fc_forward(fwd_input_src, layer->rt.output, fc_w, fc_b, Ci, Co);
#else
            sww_fc_forward(
                fwd_input_src, layer->rt.output,
                layer->p.fc.weight, layer->p.fc.bias,
                layer->p.fc.Ci, layer->p.fc.Co);
#endif
            break;
        }

        case OP_SOFTMAX:
            sww_softmax_forward(fwd_input_src, layer->rt.output, layer->out_size);
            break;

        default:
            ESP_LOGE(TAG, "unknown layer type %d at li=%d", layer->type, li);
            return 0;
        }

#if !SWW_ENERGY_EXP
        uint64_t t1 = esp_timer_get_time();
#endif
#if SWW_SRAM_STAGE
        if (layer->type == OP_BN && layer->rt.bn_invstd) {
            int C = layer->p.bn.C;
            memcpy(layer->rt.bn_invstd, w_sram + 4 * C, (size_t)C * sizeof(float));
        }
#endif
#if !SWW_ENERGY_EXP
        if (profile && profile->count < 32) {
            profile->layer_idx[profile->count] = li;
            profile->layer_us[profile->count] = t1 - t0;
            profile->core0_us[profile->count] = c0;
            profile->core1_us[profile->count] = c1;
            profile->count++;
        }
#else
        (void)profile;
#endif

#if SWW_DEBUG_OUTPUT_STATS
        sww_model_forward_dump(li, layer->out_size, layer->name);
#endif

        /* Save layer input if needed and flip ping-pong buffer */
        sww_runtime_forward_end_layer(li);
    }

    /* FC (N-2) output holds raw logits; Softmax (N-1) writes the other ping-pong buffer */
    memcpy(logits, g_sww_model.layers[N-2].rt.output, NUM_CLASSES * sizeof(float));

    uint64_t total = esp_timer_get_time() - t_start;
    if (profile) profile->total_us = total;
    return total;
}
