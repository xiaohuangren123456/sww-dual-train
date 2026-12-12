#include "sww_model_loader.h"
#include "sww_config.h"
#include "sww_model.h"
#include "sww_weights.h"

#include <string.h>
#include "esp_log.h"
#include "esp_heap_caps.h"

static const char *TAG = "sww_model_loader";

#if !SWW_DEBUG_VERBOSE
#undef  ESP_LOGI
#define ESP_LOGI( tag, fmt, ... )   do { } while (0)
#endif

sww_model_graph_t g_sww_model;

/* ============================================================
 * 权重元素总数 (用于 final 校验 + runtime 梯度/Adam 分配)
 * 注意: 这里是 float 元素数, NOT bytes
 * ============================================================ */
#define NUM_WEIGHT_ELEMS \
    (DW0_C * DW0_K + PW0_Ci * PW0_Co  + BN0_C * 4 + \
     DW1_C * DW1_K + PW1_Ci * PW1_Co  + BN1_C * 4 + \
     DW2_C * DW2_K + PW2_Ci * PW2_Co  + BN2_C * 4 + \
     DW3_C * DW3_K + PW3_Ci * PW3_Co  + BN3_C * 4 + \
     FC_IN * FC_OUT + FC_OUT)

/* ============================================================
 * 初始化
 * ============================================================ */

esp_err_t sww_model_loader_init(void)
{
    /* --- 幂等保护: 已初始化则先清理 --- */
    if (g_sww_model.weights_psram || g_sww_model.layers) {
        ESP_LOGW(TAG, "already initialized, deinit first");
        sww_model_loader_deinit();
    }

    ESP_LOGI(TAG, "=== sww_model_loader_init ===");

    /* --- 1. 一次性分配所有权重空间 (PSRAM) --- */
    size_t total_bytes = NUM_WEIGHT_ELEMS * sizeof(float);
    ESP_LOGI(TAG, "weight elems=%lu, bytes=%lu (%.1f KB)",
             (unsigned long)NUM_WEIGHT_ELEMS,
             (unsigned long)total_bytes,
             total_bytes / 1024.0f);

    float *weights = heap_caps_malloc(total_bytes, MALLOC_CAP_SPIRAM);
    if (!weights) {
        ESP_LOGE(TAG, "PSRAM alloc failed");
        return ESP_ERR_NO_MEM;
    }
    memset(weights, 0, total_bytes);

    /* --- 2. 分配 layer 表 --- */
    sww_layer_t *layers = heap_caps_calloc(NUM_SWW_LAYERS_MAX,
                                            sizeof(sww_layer_t),
                                            MALLOC_CAP_SPIRAM);
    if (!layers) {
        ESP_LOGE(TAG, "layers table alloc failed");
        heap_caps_free(weights);
        return ESP_ERR_NO_MEM;
    }

    /* --- 3. 逐层 memcpy + 填指针 (完全同步, 按 layer 顺序) --- */
    /* g_w: float element cursor (NOT bytes).
     * dst[g_w] 就是下一段权重的起始位置. */
    size_t g_w = 0;
    int    li  = 0;  /* layer index */

    /* ---- DW0: C=40, K=3 (120 elems) ---- */
    memcpy(weights + g_w, dw0_w, DW0_C * DW0_K * sizeof(float));
    layers[li].type = OP_DW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "DW0");
    layers[li].in_len  = DW0_IN_LEN;
    layers[li].out_len = DW0_OUT_LEN;
    layers[li].in_size  = DW0_IN_LEN  * DW0_C;
    layers[li].out_size = DW0_OUT_LEN * DW0_C;
    layers[li].p.dw.C      = DW0_C;
    layers[li].p.dw.K      = DW0_K;
    layers[li].p.dw.stride = DW0_STRIDE;
    layers[li].p.dw.pad    = PAD_VALID;
    layers[li].p.dw.weight = weights + g_w;
    g_w += DW0_C * DW0_K;
    li++;

    /* ---- PW0: Ci=40, Co=128 (5120 elems), 1x1, no bias ---- */
    memcpy(weights + g_w, pw0_w, PW0_Co * PW0_Ci * sizeof(float));
    layers[li].type = OP_PW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "PW0");
    layers[li].in_len  = DW0_OUT_LEN;
    layers[li].out_len = DW0_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * PW0_Ci;
    layers[li].out_size = layers[li].out_len * PW0_Co;
    layers[li].p.pw.Ci     = PW0_Ci;
    layers[li].p.pw.Co     = PW0_Co;
    layers[li].p.pw.weight = weights + g_w;
    layers[li].p.pw.bias   = NULL;
    g_w += PW0_Co * PW0_Ci;
    li++;

    /* ---- BN0: C=128, 4 params (gamma,beta,mean,var) ---- */
    memcpy(weights + g_w, bn0_gamma, BN0_C * sizeof(float));
    layers[li].type = OP_BN;
    snprintf(layers[li].name, MAX_LAYER_NAME, "BN0");
    layers[li].in_len  = PW0_OUT_LEN;
    layers[li].out_len = PW0_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * BN0_C;
    layers[li].out_size = layers[li].out_len * BN0_C;
    layers[li].p.bn.gamma = weights + g_w;  g_w += BN0_C;
    memcpy(weights + g_w, bn0_beta,  BN0_C * sizeof(float));
    layers[li].p.bn.beta  = weights + g_w;  g_w += BN0_C;
    memcpy(weights + g_w, bn0_mean,  BN0_C * sizeof(float));
    layers[li].p.bn.mean  = weights + g_w;  g_w += BN0_C;
    memcpy(weights + g_w, bn0_var,   BN0_C * sizeof(float));
    layers[li].p.bn.var   = weights + g_w;  g_w += BN0_C;
    layers[li].p.bn.C = BN0_C;
    layers[li].p.bn.training = false;
    li++;

    /* ---- ReLU0: 无权重, in_size=out_size=BN0 out ---- */
    layers[li].type = OP_RELU;
    snprintf(layers[li].name, MAX_LAYER_NAME, "ReLU0");
    layers[li].in_len  = BN0_LEN;
    layers[li].out_len = BN0_LEN;
    layers[li].in_size  = BN0_LEN * BN0_C;
    layers[li].out_size = BN0_LEN * BN0_C;
    li++;

    /* ---- Dropout0: eval=identity, training 用 dropout_mask ---- */
    layers[li].type = OP_DROPOUT;
    snprintf(layers[li].name, MAX_LAYER_NAME, "Dropout0");
    layers[li].in_len  = BN0_LEN;
    layers[li].out_len = BN0_LEN;
    layers[li].in_size  = BN0_LEN * BN0_C;
    layers[li].out_size = BN0_LEN * BN0_C;
    li++;

    /* ---- DW1: C=128, K=5 (640 elems) ---- */
    memcpy(weights + g_w, dw1_w, DW1_C * DW1_K * sizeof(float));
    layers[li].type = OP_DW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "DW1");
    layers[li].in_len  = DW1_IN_LEN;
    layers[li].out_len = DW1_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * DW1_C;
    layers[li].out_size = layers[li].out_len * DW1_C;
    layers[li].p.dw.C = DW1_C;  layers[li].p.dw.K = DW1_K;
    layers[li].p.dw.stride = 1;  layers[li].p.dw.pad = PAD_VALID;
    layers[li].p.dw.weight = weights + g_w;
    g_w += DW1_C * DW1_K;
    li++;

    /* ---- PW1: Ci=128, Co=128 (16384 elems) ---- */
    memcpy(weights + g_w, pw1_w, PW1_Co * PW1_Ci * sizeof(float));
    layers[li].type = OP_PW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "PW1");
    layers[li].in_len  = PW1_OUT_LEN;
    layers[li].out_len = PW1_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * PW1_Ci;
    layers[li].out_size = layers[li].out_len * PW1_Co;
    layers[li].p.pw.Ci = PW1_Ci;  layers[li].p.pw.Co = PW1_Co;
    layers[li].p.pw.weight = weights + g_w;
    layers[li].p.pw.bias   = NULL;
    g_w += PW1_Co * PW1_Ci;
    li++;

    /* ---- BN1: C=128 ---- */
    memcpy(weights + g_w, bn1_gamma, BN1_C * sizeof(float));
    layers[li].type = OP_BN;
    snprintf(layers[li].name, MAX_LAYER_NAME, "BN1");
    layers[li].in_len  = BN1_LEN;
    layers[li].out_len = BN1_LEN;
    layers[li].in_size  = layers[li].in_len  * BN1_C;
    layers[li].out_size = layers[li].out_len * BN1_C;
    layers[li].p.bn.gamma = weights + g_w;  g_w += BN1_C;
    memcpy(weights + g_w, bn1_beta,  BN1_C * sizeof(float));
    layers[li].p.bn.beta  = weights + g_w;  g_w += BN1_C;
    memcpy(weights + g_w, bn1_mean,  BN1_C * sizeof(float));
    layers[li].p.bn.mean  = weights + g_w;  g_w += BN1_C;
    memcpy(weights + g_w, bn1_var,   BN1_C * sizeof(float));
    layers[li].p.bn.var   = weights + g_w;  g_w += BN1_C;
    layers[li].p.bn.C = BN1_C;
    layers[li].p.bn.training = false;
    li++;

    /* ---- ReLU1 ---- */
    layers[li].type = OP_RELU;
    snprintf(layers[li].name, MAX_LAYER_NAME, "ReLU1");
    layers[li].in_len  = BN1_LEN;
    layers[li].out_len = BN1_LEN;
    layers[li].in_size  = BN1_LEN * BN1_C;
    layers[li].out_size = BN1_LEN * BN1_C;
    li++;

    /* ---- Dropout1 ---- */
    layers[li].type = OP_DROPOUT;
    snprintf(layers[li].name, MAX_LAYER_NAME, "Dropout1");
    layers[li].in_len  = BN1_LEN;
    layers[li].out_len = BN1_LEN;
    layers[li].in_size  = BN1_LEN * BN1_C;
    layers[li].out_size = BN1_LEN * BN1_C;
    li++;

    /* ---- DW2: C=128, K=10 (1280 elems) ---- */
    memcpy(weights + g_w, dw2_w, DW2_C * DW2_K * sizeof(float));
    layers[li].type = OP_DW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "DW2");
    layers[li].in_len  = DW2_IN_LEN;
    layers[li].out_len = DW2_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * DW2_C;
    layers[li].out_size = layers[li].out_len * DW2_C;
    layers[li].p.dw.C = DW2_C;  layers[li].p.dw.K = DW2_K;
    layers[li].p.dw.stride = 1;  layers[li].p.dw.pad = PAD_VALID;
    layers[li].p.dw.weight = weights + g_w;
    g_w += DW2_C * DW2_K;
    li++;

    /* ---- PW2: Ci=128, Co=128 (16384 elems) ---- */
    memcpy(weights + g_w, pw2_w, PW2_Co * PW2_Ci * sizeof(float));
    layers[li].type = OP_PW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "PW2");
    layers[li].in_len  = PW2_OUT_LEN;
    layers[li].out_len = PW2_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * PW2_Ci;
    layers[li].out_size = layers[li].out_len * PW2_Co;
    layers[li].p.pw.Ci = PW2_Ci;  layers[li].p.pw.Co = PW2_Co;
    layers[li].p.pw.weight = weights + g_w;
    layers[li].p.pw.bias   = NULL;
    g_w += PW2_Co * PW2_Ci;
    li++;

    /* ---- BN2: C=128 ---- */
    memcpy(weights + g_w, bn2_gamma, BN2_C * sizeof(float));
    layers[li].type = OP_BN;
    snprintf(layers[li].name, MAX_LAYER_NAME, "BN2");
    layers[li].in_len  = BN2_LEN;
    layers[li].out_len = BN2_LEN;
    layers[li].in_size  = layers[li].in_len  * BN2_C;
    layers[li].out_size = layers[li].out_len * BN2_C;
    layers[li].p.bn.gamma = weights + g_w;  g_w += BN2_C;
    memcpy(weights + g_w, bn2_beta,  BN2_C * sizeof(float));
    layers[li].p.bn.beta  = weights + g_w;  g_w += BN2_C;
    memcpy(weights + g_w, bn2_mean,  BN2_C * sizeof(float));
    layers[li].p.bn.mean  = weights + g_w;  g_w += BN2_C;
    memcpy(weights + g_w, bn2_var,   BN2_C * sizeof(float));
    layers[li].p.bn.var   = weights + g_w;  g_w += BN2_C;
    layers[li].p.bn.C = BN2_C;
    layers[li].p.bn.training = false;
    li++;

    /* ---- ReLU2 ---- */
    layers[li].type = OP_RELU;
    snprintf(layers[li].name, MAX_LAYER_NAME, "ReLU2");
    layers[li].in_len  = BN2_LEN;
    layers[li].out_len = BN2_LEN;
    layers[li].in_size  = BN2_LEN * BN2_C;
    layers[li].out_size = BN2_LEN * BN2_C;
    li++;

    /* ---- Dropout2 ---- */
    layers[li].type = OP_DROPOUT;
    snprintf(layers[li].name, MAX_LAYER_NAME, "Dropout2");
    layers[li].in_len  = BN2_LEN;
    layers[li].out_len = BN2_LEN;
    layers[li].in_size  = BN2_LEN * BN2_C;
    layers[li].out_size = BN2_LEN * BN2_C;
    li++;

    /* ---- DW3: C=128, K=15 (1920 elems) ---- */
    memcpy(weights + g_w, dw3_w, DW3_C * DW3_K * sizeof(float));
    layers[li].type = OP_DW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "DW3");
    layers[li].in_len  = DW3_IN_LEN;
    layers[li].out_len = DW3_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * DW3_C;
    layers[li].out_size = layers[li].out_len * DW3_C;
    layers[li].p.dw.C = DW3_C;  layers[li].p.dw.K = DW3_K;
    layers[li].p.dw.stride = 1;  layers[li].p.dw.pad = PAD_VALID;
    layers[li].p.dw.weight = weights + g_w;
    g_w += DW3_C * DW3_K;
    li++;

    /* ---- PW3: Ci=128, Co=32 (4096 elems) ---- */
    memcpy(weights + g_w, pw3_w, PW3_Co * PW3_Ci * sizeof(float));
    layers[li].type = OP_PW;
    snprintf(layers[li].name, MAX_LAYER_NAME, "PW3");
    layers[li].in_len  = PW3_OUT_LEN;
    layers[li].out_len = PW3_OUT_LEN;
    layers[li].in_size  = layers[li].in_len  * PW3_Ci;
    layers[li].out_size = layers[li].out_len * PW3_Co;
    layers[li].p.pw.Ci = PW3_Ci;  layers[li].p.pw.Co = PW3_Co;
    layers[li].p.pw.weight = weights + g_w;
    layers[li].p.pw.bias   = NULL;
    g_w += PW3_Co * PW3_Ci;
    li++;

    /* ---- BN3: C=32 ---- */
    memcpy(weights + g_w, bn3_gamma, BN3_C * sizeof(float));
    layers[li].type = OP_BN;
    snprintf(layers[li].name, MAX_LAYER_NAME, "BN3");
    layers[li].in_len  = BN3_LEN;
    layers[li].out_len = BN3_LEN;
    layers[li].in_size  = layers[li].in_len  * BN3_C;
    layers[li].out_size = layers[li].out_len * BN3_C;
    layers[li].p.bn.gamma = weights + g_w;  g_w += BN3_C;
    memcpy(weights + g_w, bn3_beta,  BN3_C * sizeof(float));
    layers[li].p.bn.beta  = weights + g_w;  g_w += BN3_C;
    memcpy(weights + g_w, bn3_mean,  BN3_C * sizeof(float));
    layers[li].p.bn.mean  = weights + g_w;  g_w += BN3_C;
    memcpy(weights + g_w, bn3_var,   BN3_C * sizeof(float));
    layers[li].p.bn.var   = weights + g_w;  g_w += BN3_C;
    layers[li].p.bn.C = BN3_C;
    layers[li].p.bn.training = false;
    li++;

    /* ---- ReLU3 ---- */
    layers[li].type = OP_RELU;
    snprintf(layers[li].name, MAX_LAYER_NAME, "ReLU3");
    layers[li].in_len  = BN3_LEN;
    layers[li].out_len = BN3_LEN;
    layers[li].in_size  = BN3_LEN * BN3_C;
    layers[li].out_size = BN3_LEN * BN3_C;
    li++;

    /* ---- Dropout3 ---- */
    layers[li].type = OP_DROPOUT;
    snprintf(layers[li].name, MAX_LAYER_NAME, "Dropout3");
    layers[li].in_len  = BN3_LEN;
    layers[li].out_len = BN3_LEN;
    layers[li].in_size  = BN3_LEN * BN3_C;
    layers[li].out_size = BN3_LEN * BN3_C;
    li++;

    /* ---- FC: Ci=32, Co=3 (96 + 3 = 99 elems) ---- */
    memcpy(weights + g_w, fc_w, FC_OUT * FC_IN * sizeof(float));
    layers[li].type = OP_FC;
    snprintf(layers[li].name, MAX_LAYER_NAME, "FC");
    layers[li].in_len  = 1;
    layers[li].out_len = 1;
    layers[li].in_size  = FC_IN;
    layers[li].out_size = FC_OUT;
    layers[li].p.fc.Ci = FC_IN;
    layers[li].p.fc.Co = FC_OUT;
    layers[li].p.fc.weight = weights + g_w;  g_w += FC_OUT * FC_IN;
    memcpy(weights + g_w, fc_b, FC_OUT * sizeof(float));
    layers[li].p.fc.bias   = weights + g_w;  g_w += FC_OUT;
    li++;

    /* ---- Softmax: 无权重 ---- */
    layers[li].type = OP_SOFTMAX;
    snprintf(layers[li].name, MAX_LAYER_NAME, "Softmax");
    layers[li].in_len  = 1;
    layers[li].out_len = 1;
    layers[li].in_size  = FC_OUT;
    layers[li].out_size = FC_OUT;
    li++;

    /* --- 4. Final 校验: g_w 必须等于 NUM_WEIGHT_ELEMS --- */
    if (g_w != (size_t)NUM_WEIGHT_ELEMS) {
        ESP_LOGE(TAG, "weight elem mismatch: actual=%lu expected=%lu",
                 (unsigned long)g_w, (unsigned long)NUM_WEIGHT_ELEMS);
        goto fail;
    }
    ESP_LOGI(TAG, "weight memcpy OK: %lu elems = %lu bytes",
             (unsigned long)g_w, (unsigned long)(g_w * sizeof(float)));

    /* --- 5. 写入 model graph --- */
    g_sww_model.weights_psram     = weights;
    g_sww_model.layers             = layers;
    g_sww_model.num_layers         = li;
    g_sww_model.weights_total_bytes = total_bytes;

    sww_model_dump_info();
    return ESP_OK;

fail:
    ESP_LOGE(TAG, "init failed at layer %d, elem cursor %lu",
             li, (unsigned long)g_w);
    heap_caps_free(weights);
    heap_caps_free(layers);
    return ESP_ERR_INVALID_SIZE;
}

/* ============================================================
 * 释放
 * 顺序: 先 deinit runtime (释放 gradients/adam, 清 model 里的对应指针)
 *       再 deinit model_loader (释放 weights + layers)
 * ============================================================ */
void sww_model_loader_deinit(void)
{
    if (g_sww_model.layers) {
        heap_caps_free(g_sww_model.layers);
        g_sww_model.layers = NULL;
    }
    if (g_sww_model.weights_psram) {
        heap_caps_free(g_sww_model.weights_psram);
        g_sww_model.weights_psram = NULL;
    }
    /* runtime 可能还引用: 置 NULL 防止悬空 */
    g_sww_model.gradients_psram    = NULL;
    g_sww_model.adam_m             = NULL;
    g_sww_model.adam_v             = NULL;
    g_sww_model.num_layers         = 0;
    g_sww_model.weights_total_bytes = 0;
    ESP_LOGI(TAG, "deinit done");
}

/* ============================================================
 * Dump
 * ============================================================ */

static const char *type_name(sww_layer_type_t t)
{
    switch (t) {
        case OP_DW:      return "DW";
        case OP_PW:      return "PW";
        case OP_BN:      return "BN";
        case OP_RELU:    return "ReLU";
        case OP_DROPOUT: return "Dropout";
        case OP_FLATTEN: return "Flatten";
        case OP_FC:      return "FC";
        case OP_SOFTMAX: return "Softmax";
        default:         return "?";
    }
}

void sww_model_dump_info(void)
{
    ESP_LOGI(TAG, "--- Model graph (%d layers) ---", g_sww_model.num_layers);
    ESP_LOGI(TAG, "%-4s %-6s %-8s %-10s %-10s %-10s %s",
             "idx", "type", "name", "in_size", "out_size", "w_elems", "weight_ptr");
    ESP_LOGI(TAG, "---- ------ -------- ---------- ---------- ---------- ----------");

    float *pw_cur = g_sww_model.weights_psram;
    size_t w_cur_elem = 0;

    for (int i = 0; i < g_sww_model.num_layers; i++) {
        sww_layer_t *l = &g_sww_model.layers[i];
        size_t w_elem = 0;
        float *wp = NULL;

        switch (l->type) {
            case OP_DW:  w_elem = l->p.dw.C * l->p.dw.K;  wp = l->p.dw.weight; break;
            case OP_PW:  w_elem = l->p.pw.Co * l->p.pw.Ci; wp = l->p.pw.weight; break;
            case OP_BN:  w_elem = l->p.bn.gamma ? 4 * 0 : 0;
                         /* BN: gamma,beta,mean,var 各 [C] */
                         if (l->p.bn.gamma) w_elem = 4 * ((l->out_size / l->out_len));
                         wp = l->p.bn.gamma; break;
            case OP_FC:  w_elem = l->p.fc.Co * l->p.fc.Ci + l->p.fc.Co; wp = l->p.fc.weight; break;
            default: w_elem = 0; wp = NULL; break;
        }

        ESP_LOGI(TAG, "[%02d] %-6s %-8s in=%-10d out=%-10d w_elem=%-10lu ptr=%p",
                 i, type_name(l->type), l->name,
                 l->in_size, l->out_size,
                 (unsigned long)w_elem, wp);

        if (wp && wp == pw_cur) {
            pw_cur += w_elem;
            w_cur_elem += w_elem;
        }
    }

    ESP_LOGI(TAG, "total weight elems = %lu (expect %d)",
             (unsigned long)w_cur_elem, NUM_WEIGHT_ELEMS);
}
