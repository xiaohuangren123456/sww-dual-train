#include "sww_model_backward.h"
#include "sww_runtime.h"
#include "sww_ops.h"
#include "sww_ops_opt.h"
#include "sww_layout.h"
#include "sww_dual.h"
#include "sww_config.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <string.h>

static const char *TAG = "sww_model_bwd";

/* 梯度指针计算 — 与 main.c 完全一致:
 *   gradients_psram 和 weights_psram 布局相同, 用 weight 指针的 offset 直接定位.
 *   ★ 必须处理 NULL (PW 层 use_bias=False 时 bias=NULL) ★
 *   不依赖任何顺序, 不会 desync. */
static inline float *GRAD_OFF(float *w)
{
    if (!w) return NULL;
    return g_sww_model.gradients_psram + (w - g_sww_model.weights_psram);
}

uint64_t sww_model_backward_run(
    const float *dlogits, bool training,
    sww_bwd_profile_t *profile)
{
    uint64_t t_start = esp_timer_get_time();
    int N = g_sww_model.num_layers;

    /* 清零梯度池 */
    memset(g_sww_model.gradients_psram, 0, g_sww_model.weights_total_bytes);

    /* ★ backward_start 内部已 memset 两块 pingpong 到零 + 写 dlogits ★
     * 返回后 pingpong_A/B 状态:
     *   ping_pong_which=0 → dlogits 在 pingpong_B (opposite)
     *   ping_pong_which=1 → dlogits 在 pingpong_A (opposite) */
    sww_runtime_backward_start((float *)dlogits);

    /* ★ 关键: backward 用显式 d_cur/d_next + swap — 和 inline main.c 完全一致
     *   d_cur  = dOutput from next layer (pingpong)
     *   d_next = dInput to prev layer   (pingpong, DW 用 += 调用前必须清零)
     *   layer->rt.output 是 forward buffer, 不用于 backward scratch! ★ */
    float *d_cur  = g_sww_runtime.ping_pong_which
                  ? g_sww_runtime.ping_pong_A
                  : g_sww_runtime.ping_pong_B;
    float *d_next = g_sww_runtime.ping_pong_which
                  ? g_sww_runtime.ping_pong_B
                  : g_sww_runtime.ping_pong_A;

    /* === FC backward (li = N-2) ===
     * FC 是 backward 第一个算 gradient 的层 (Softmax CE 已合并) */
    int li = N - 2;
    sww_layer_t *L = &g_sww_model.layers[li];

    uint64_t t0 = esp_timer_get_time();
    uint64_t c0 = 0, c1 = 0;

    sww_fc_backward(
        L->rt.input,                              /* saved input (Dropout3 output) */
        d_cur,                                     /* d_output = dlogits */
        d_next,                                    /* d_input → FC dInput 写这里 */
        L->p.fc.weight,
        GRAD_OFF(L->p.fc.weight),
        GRAD_OFF(L->p.fc.bias),
        L->p.fc.Ci, L->p.fc.Co);

    uint64_t t1 = esp_timer_get_time();
    if (profile && profile->count < 32) {
        profile->layer_idx[profile->count] = li;
        profile->layer_us[profile->count] = t1 - t0;
        profile->core0_us[profile->count] = c0;
        profile->core1_us[profile->count] = c1;
        profile->count++;
    }

    /* swap: FC dInput 现在在 d_next, 下一层把它当 dOutput */
    { float *tmp = d_cur; d_cur = d_next; d_next = tmp; }

    /* === 通用反向循环: N-3 → 0 === */
    for (li = N - 3; li >= 0; li--) {
        L = &g_sww_model.layers[li];

        t0 = esp_timer_get_time();
        c0 = 0; c1 = 0;

        switch (L->type) {

        case OP_SOFTMAX:
            /* Softmax CE 已合并 */
            break;

        case OP_DROPOUT:
            /* eval mode = identity */
            memcpy(d_next, d_cur, L->out_size * sizeof(float));
            break;

        case OP_RELU:
            sww_relu_backward(
                L->rt.input,    /* saved forward input (ReLU mask) */
                d_cur,          /* d_output from next layer */
                d_next,         /* d_input → prev layer */
                L->out_size);
            break;

        case OP_BN: {
#if SWW_USE_OPT_LAYOUT
            sww_opt_bn_backward(
                L->rt.input,
                d_cur,
                L->p.bn.gamma, L->p.bn.mean, L->p.bn.var,
                L->rt.bn_invstd,
                d_next,
                GRAD_OFF(L->p.bn.gamma),
                GRAD_OFF(L->p.bn.beta),
                BN_EPSILON, L->out_len, L->p.bn.C);
#else
            sww_bn_backward(
                L->rt.input,
                d_cur,
                L->p.bn.gamma, L->p.bn.mean, L->p.bn.var,
                L->rt.bn_invstd,
                d_next,
                GRAD_OFF(L->p.bn.gamma),
                GRAD_OFF(L->p.bn.beta),
                BN_EPSILON, L->out_len, L->p.bn.C);
#endif
            break;
        }

        case OP_PW: {
            int Ci = L->p.pw.Ci, Co = L->p.pw.Co;
#if ENABLE_DUAL
            /* 双核 k_pw_bwd_i 使用 += 累加, 调用前必须清零 d_next */
            memset(d_next, 0, L->in_size * sizeof(float));
            /* 拆两次: dW 按 Co 分, dInput 按 Ci 分 — 零 cross-core write conflict */
            uint64_t c0w = 0, c1w = 0, c0i = 0, c1i = 0;
            sww_dual_pw_conv1d_backward_weight(
                L->rt.input, d_cur, L->p.pw.weight,
                GRAD_OFF(L->p.pw.weight),
                L->in_len, L->out_len, Ci, Co, &c0w, &c1w);
            sww_dual_pw_conv1d_backward_input(
                L->rt.input, d_cur, L->p.pw.weight,
                d_next,
                L->in_len, L->out_len, Ci, Co, &c0i, &c1i);
            c0 = c0w + c0i;  c1 = c1w + c1i;
#elif SWW_USE_OPT_LAYOUT
            /* sww_opt_pw_conv1d_backward 内部已清零 d_input, 无需重复 memset */
            sww_opt_pw_conv1d_backward(
                L->rt.input, d_cur, L->p.pw.weight,
                d_next,
                GRAD_OFF(L->p.pw.weight),
                L->in_len, L->out_len, Ci, Co);
#else
            sww_pw_conv1d_backward(
                L->rt.input, d_cur, L->p.pw.weight,
                d_next,
                GRAD_OFF(L->p.pw.weight),
                L->in_len, L->out_len, Ci, Co);
#endif
            break;
        }

        case OP_DW: {
            int C = L->p.dw.C, K = L->p.dw.K;
            /* 🔥 DW backward dInput 用 += 跨时间步累加, 调用前必须清零 d_next!
             *    不清零会把 forward 残留脏值加进梯度, 从 DW3 一路污染到 DW0 */
            memset(d_next, 0, L->in_size * sizeof(float));
#if ENABLE_DUAL
            sww_dual_dw_conv1d_backward(
                L->rt.input, d_cur, L->p.dw.weight,
                d_next, GRAD_OFF(L->p.dw.weight),
                L->in_len, L->out_len, C, K, &c0, &c1);
#elif SWW_USE_OPT_LAYOUT
            sww_opt_dw_conv1d_backward(
                L->rt.input, d_cur, L->p.dw.weight,
                d_next, GRAD_OFF(L->p.dw.weight),
                L->in_len, L->out_len, C, K);
#else
            sww_dw_conv1d_backward(
                L->rt.input, d_cur, L->p.dw.weight,
                d_next, GRAD_OFF(L->p.dw.weight),
                L->in_len, L->out_len, C, K);
#endif
            break;
        }

        default:
            ESP_LOGE(TAG, "unknown layer type %d at li=%d", L->type, li);
            return 0;
        }

        /* swap: 本层 d_input 现在在 d_next, 下一层把它当 d_output */
        { float *tmp = d_cur; d_cur = d_next; d_next = tmp; }

        t1 = esp_timer_get_time();
        if (profile && profile->count < 32) {
            profile->layer_idx[profile->count] = li;
            profile->layer_us[profile->count] = t1 - t0;
            profile->core0_us[profile->count] = c0;
            profile->core1_us[profile->count] = c1;
            profile->count++;
        }
    }

    uint64_t total = esp_timer_get_time() - t_start;
    if (profile) profile->total_us = total;
    return total;
}
