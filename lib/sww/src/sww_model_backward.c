#include "sww_model_backward.h"
#include "sww_runtime.h"
#include "sww_ops.h"
#include "sww_layout.h"
#include "sww_dual.h"
#include "sww_config.h"
#include "esp_log.h"
#include "esp_timer.h"
#include <string.h>

static const char *TAG = "sww_model_bwd";

/* Map weight pointer in weights_psram to matching gradient pointer in gradients_psram */
static inline float *GRAD_OFF(float *w)
{
    if (!w) return NULL;
    return g_sww_model.gradients_psram + (w - g_sww_model.weights_psram);
}

uint64_t sww_model_backward_run(
    const float *dlogits, bool training,
    sww_bwd_profile_t *profile)
{
#if !SWW_ENERGY_EXP
    uint64_t t_start = esp_timer_get_time();
#endif
    int N = g_sww_model.num_layers;

#if !SWW_SRAM_STAGE
    /* Zero gradient buffer */
    memset(g_sww_model.gradients_psram, 0, g_sww_model.weights_total_bytes);
#endif

    /* backward_start clears both ping-pong buffers and writes dlogits into:
     *   ping_pong_which == 0 -> ping_pong_A
     *   ping_pong_which == 1 -> ping_pong_B */
    sww_runtime_backward_start((float *)dlogits);

    /* Select d_cur (holds dlogits) and d_next (scratch) matching backward_start */
    float *d_cur  = (g_sww_runtime.ping_pong_which == 0)
                  ? g_sww_runtime.ping_pong_A
                  : g_sww_runtime.ping_pong_B;
    float *d_next = (g_sww_runtime.ping_pong_which == 0)
                  ? g_sww_runtime.ping_pong_B
                  : g_sww_runtime.ping_pong_A;

    /* FC backward (li = N-2; Softmax CE is fused into dlogits) */
    int li = N - 2;
    sww_layer_t *L = &g_sww_model.layers[li];

#if SWW_SRAM_STAGE
    float *w_sram   = g_sww_runtime.sram_w_buf;
    float *g_sram   = g_sww_runtime.sram_g_buf;
    float *act_sram = g_sww_runtime.sram_act_buf;
    memcpy(act_sram, L->rt.input, (size_t)L->in_size * sizeof(float));
    memcpy(w_sram, L->p.fc.weight,
           (size_t)L->p.fc.Ci * L->p.fc.Co * sizeof(float));
#endif

#if !SWW_ENERGY_EXP
    uint64_t t0 = esp_timer_get_time();
#endif
    uint64_t c0 = 0, c1 = 0;

#if SWW_SRAM_STAGE
    sww_fc_backward(
        act_sram,
        d_cur,
        d_next,
        w_sram,
        g_sram,
        g_sram + (size_t)L->p.fc.Ci * L->p.fc.Co,
        L->p.fc.Ci, L->p.fc.Co);
#else
    sww_fc_backward(
        L->rt.input,                              /* saved input (ReLU3 output) */
        d_cur,                                     /* d_output = dlogits */
        d_next,                                    /* d_input written here */
        L->p.fc.weight,
        GRAD_OFF(L->p.fc.weight),
        GRAD_OFF(L->p.fc.bias),
        L->p.fc.Ci, L->p.fc.Co);
#endif

#if !SWW_ENERGY_EXP
    uint64_t t1 = esp_timer_get_time();
    if (profile && profile->count < 32) {
        profile->layer_idx[profile->count] = li;
        profile->layer_us[profile->count] = t1 - t0;
        profile->core0_us[profile->count] = c0;
        profile->core1_us[profile->count] = c1;
        profile->count++;
    }
#endif

    /* Swap: FC d_input becomes d_output for the previous layer */
    { float *tmp = d_cur; d_cur = d_next; d_next = tmp; }

    /* Reverse pass over remaining layers (N-3 .. 0) */
    for (li = N - 3; li >= 0; li--) {
        L = &g_sww_model.layers[li];

#if SWW_SRAM_STAGE
        if (L->type != OP_SOFTMAX) {
            memcpy(act_sram, L->rt.input, (size_t)L->in_size * sizeof(float));
        }
        switch (L->type) {
        case OP_BN: {
            int C = L->p.bn.C;
            size_t cbytes = (size_t)C * sizeof(float);
            memcpy(w_sram + 0 * C, L->p.bn.gamma, cbytes);
            memcpy(w_sram + 1 * C, L->p.bn.mean,  cbytes);
            memcpy(w_sram + 2 * C, L->p.bn.var,   cbytes);
            if (L->rt.bn_invstd) {
                memcpy(w_sram + 3 * C, L->rt.bn_invstd, cbytes);
            }
            break;
        }
        case OP_PW:
            memcpy(w_sram, L->p.pw.weight,
                   (size_t)L->p.pw.Ci * L->p.pw.Co * sizeof(float));
            break;
        case OP_DW:
            memcpy(w_sram, L->p.dw.weight,
                   (size_t)L->p.dw.C * L->p.dw.K * sizeof(float));
            break;
        default:
            break;
        }
#endif

#if !SWW_ENERGY_EXP
        t0 = esp_timer_get_time();
#endif
        c0 = 0; c1 = 0;

        switch (L->type) {

        case OP_SOFTMAX:
            /* Fused with Cross-Entropy */
            break;

        case OP_RELU:
#if SWW_SRAM_STAGE
            sww_relu_backward(act_sram, d_cur, d_next, L->out_size);
#else
            sww_relu_backward(
                L->rt.input,    /* saved forward input (ReLU mask) */
                d_cur,          /* d_output from next layer */
                d_next,         /* d_input -> prev layer */
                L->out_size);
#endif
            break;

        case OP_BN: {
#if SWW_SRAM_STAGE
            int C = L->p.bn.C;
            sww_bn_backward(
                act_sram,
                d_cur,
                w_sram + 0 * C, w_sram + 1 * C, w_sram + 2 * C,
                L->rt.bn_invstd ? (w_sram + 3 * C) : NULL,
                d_next,
                g_sram,
                g_sram + C,
                BN_EPSILON, L->out_len, C);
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
#if SWW_SRAM_STAGE
            const float *pw_in = act_sram;
            const float *pw_w  = w_sram;
            float       *pw_dw = g_sram;
#else
            const float *pw_in = L->rt.input;
            const float *pw_w  = L->p.pw.weight;
            float       *pw_dw = GRAD_OFF(L->p.pw.weight);
#endif
#if ENABLE_DUAL
            /* Clear d_next before accumulating dInput */
            memset(d_next, 0, L->in_size * sizeof(float));
            /* Split into disjoint weight (Co) and input (Ci) passes */
            uint64_t c0w = 0, c1w = 0, c0i = 0, c1i = 0;
            sww_dual_pw_conv1d_backward_weight(
                pw_in, d_cur, pw_w,
                pw_dw,
                L->in_len, L->out_len, Ci, Co, &c0w, &c1w);
            sww_dual_pw_conv1d_backward_input(
                pw_in, d_cur, pw_w,
                d_next,
                L->in_len, L->out_len, Ci, Co, &c0i, &c1i);
            c0 = c0w + c0i;  c1 = c1w + c1i;
#else
            /* sww_pw_conv1d_backward clears d_input internally */
            sww_pw_conv1d_backward(
                pw_in, d_cur, pw_w,
                d_next,
                pw_dw,
                L->in_len, L->out_len, Ci, Co);
#endif
            break;
        }

        case OP_DW: {
            int C = L->p.dw.C, K = L->p.dw.K;
#if SWW_SRAM_STAGE
            const float *dw_in = act_sram;
            const float *dw_w  = w_sram;
            float       *dw_dw = g_sram;
#else
            const float *dw_in = L->rt.input;
            const float *dw_w  = L->p.dw.weight;
            float       *dw_dw = GRAD_OFF(L->p.dw.weight);
#endif
            /* Clear d_next before DW dInput += accumulation */
            memset(d_next, 0, L->in_size * sizeof(float));
#if ENABLE_DUAL
            sww_dual_dw_conv1d_backward(
                dw_in, d_cur, dw_w,
                d_next, dw_dw,
                L->in_len, L->out_len, C, K, &c0, &c1);
#else
            sww_dw_conv1d_backward(
                dw_in, d_cur, dw_w,
                d_next, dw_dw,
                L->in_len, L->out_len, C, K);
#endif
            break;
        }

        default:
            ESP_LOGE(TAG, "unknown layer type %d at li=%d", L->type, li);
            return 0;
        }

        /* Swap d_cur and d_next for the preceding layer */
        { float *tmp = d_cur; d_cur = d_next; d_next = tmp; }

#if !SWW_ENERGY_EXP
        t1 = esp_timer_get_time();
        if (profile && profile->count < 32) {
            profile->layer_idx[profile->count] = li;
            profile->layer_us[profile->count] = t1 - t0;
            profile->core0_us[profile->count] = c0;
            profile->core1_us[profile->count] = c1;
            profile->count++;
        }
#endif
    }

#if !SWW_ENERGY_EXP
    uint64_t total = esp_timer_get_time() - t_start;
    if (profile) profile->total_us = total;
    return total;
#else
    (void)profile;
    return 0;
#endif
}
