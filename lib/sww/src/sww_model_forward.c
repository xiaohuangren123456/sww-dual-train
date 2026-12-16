#include "sww_model_forward.h"
#include "sww_runtime.h"
#include "sww_ops.h"
#include "sww_ops_opt.h"
#include "sww_layout.h"
#include "sww_dual.h"
#include "sww_config.h"
#include "esp_log.h"
#include "esp_timer.h"

static const char *TAG = "sww_model_fwd";

/* ---------- 统计工具: 均值 + 标准差 ---------- */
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

/* 打印前 n 层的 output 均值/标准差 (和 PC 端对比用) */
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

        /* ★ forward input 来源: li=0 用 sample, li>0 用 pingpong opposite
         *   同时存一份到 saved pool (rt.input) — backward 要用
         *   layer->rt.output 是 pingpong opposite, ops 直接写它 ★ */
        float *fwd_input_src;
        if (li == 0) {
#if SWW_USE_OPT_LAYOUT
            /* sww_runtime_forward_start 已将样本重排为 [C, T] 存入 layers[0].rt.input */
            fwd_input_src = layer->rt.input;
#else
            fwd_input_src = (float *)input;
#endif
        } else {
            fwd_input_src = g_sww_runtime.ping_pong_which
                ? g_sww_runtime.ping_pong_A
                : g_sww_runtime.ping_pong_B;
            memcpy(layer->rt.input, fwd_input_src,
                   (size_t)layer->in_size * sizeof(float));
        }

        uint64_t t0 = esp_timer_get_time();
        uint64_t c0 = 0, c1 = 0;

        switch (layer->type) {

        case OP_DW:
#if ENABLE_DUAL
            sww_dual_dw_conv1d_forward(
                fwd_input_src, layer->rt.output, layer->p.dw.weight,
                layer->in_len, layer->out_len,
                layer->p.dw.C, layer->p.dw.K, &c0, &c1);
#elif SWW_USE_OPT_LAYOUT
            sww_opt_dw_conv1d_forward(
                fwd_input_src, layer->rt.output, layer->p.dw.weight,
                layer->in_len, layer->out_len,
                layer->p.dw.C, layer->p.dw.K);
#else
            sww_dw_conv1d_forward(
                fwd_input_src, layer->rt.output, layer->p.dw.weight,
                layer->in_len, layer->out_len,
                layer->p.dw.C, layer->p.dw.K);
#endif
            break;

        case OP_PW:
#if ENABLE_DUAL
            sww_dual_pw_conv1d_forward(
                fwd_input_src, layer->rt.output,
                layer->p.pw.weight,
                layer->in_len, layer->out_len,
                layer->p.pw.Ci, layer->p.pw.Co, &c0, &c1);
#elif SWW_USE_OPT_LAYOUT
            sww_opt_pw_conv1d_forward(
                fwd_input_src, layer->rt.output,
                layer->p.pw.weight,
                layer->in_len, layer->out_len,
                layer->p.pw.Ci, layer->p.pw.Co);
#else
            sww_pw_conv1d_forward(
                fwd_input_src, layer->rt.output,
                layer->p.pw.weight,
                layer->in_len, layer->out_len,
                layer->p.pw.Ci, layer->p.pw.Co);
#endif
            break;

        case OP_BN:
#if SWW_USE_OPT_LAYOUT
            sww_opt_bn_forward(
                fwd_input_src, layer->rt.output,
                layer->p.bn.gamma, layer->p.bn.beta,
                layer->p.bn.mean, layer->p.bn.var,
                layer->rt.bn_invstd,
                BN_EPSILON,
                layer->out_len,
                layer->p.bn.C);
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

        case OP_RELU:
            sww_relu_forward(fwd_input_src, layer->rt.output, layer->out_size);
            break;

        case OP_DROPOUT:
            if (training) {
                sww_dropout_forward(
                    fwd_input_src, layer->rt.output,
                    layer->rt.dropout_mask, layer->out_size, DROPOUT_RATE);
            } else {
                memcpy(layer->rt.output, fwd_input_src, layer->out_size * sizeof(float));
            }
            break;

        case OP_FC:
            sww_fc_forward(
                fwd_input_src, layer->rt.output,
                layer->p.fc.weight, layer->p.fc.bias,
                layer->p.fc.Ci, layer->p.fc.Co);
            break;

        case OP_SOFTMAX:
            sww_softmax_forward(fwd_input_src, layer->rt.output, layer->out_size);
            break;

        default:
            ESP_LOGE(TAG, "unknown layer type %d at li=%d", layer->type, li);
            return 0;
        }

        uint64_t t1 = esp_timer_get_time();
        if (profile && profile->count < 32) {
            profile->layer_idx[profile->count] = li;
            profile->layer_us[profile->count] = t1 - t0;
            profile->core0_us[profile->count] = c0;
            profile->core1_us[profile->count] = c1;
            profile->count++;
        }

#if SWW_DEBUG_OUTPUT_STATS
        sww_model_forward_dump(li, layer->out_size, layer->name);
#endif

        /* ops 完成后: 存 saved pool + 切 pingpong */
        sww_runtime_forward_end_layer(li);
    }

    /* forward loop 结束后 FC (N-2) 的 rt.output 指向 raw logits
     * Softmax 层 (N-1) 写另一块 pingpong, 不覆盖它
     * ★ 不能用 forward_get_output() — 那是 Softmax 概率, 给 CE 用的是 FC raw logits ★ */
    memcpy(logits, g_sww_model.layers[N-2].rt.output, NUM_CLASSES * sizeof(float));

    uint64_t total = esp_timer_get_time() - t_start;
    if (profile) profile->total_us = total;
    return total;
}
