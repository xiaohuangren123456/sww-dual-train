#ifndef SWW_MODEL_LOADER_H
#define SWW_MODEL_LOADER_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"
#include "sww_config.h"

typedef struct sww_layer_runtime {
    float *input;           /* saved input for backward, = saved_inputs_pool + layer_offset */
    float *output;          /* 当前层输出, forward 时 = ping_pong_A/B, backward 时复用 */
    float *dropout_mask;    /* 训练 only, 与 output 同长度 */

    /* BN forward 中间量 (训练时需要保存 batch 统计量) */
    float *bn_invstd;       /* 1 / sqrt(var + eps), per-channel, 用于 backward 简化 */
} sww_layer_runtime_t;

typedef struct sww_layer {
    sww_layer_type_t type;
    char             name[MAX_LAYER_NAME];

    /* --- Forward params (layer-specific) --- */
    union {
        struct {
            float *weight;      /* [C, K] row-major: dw_w[c*K + k] */
            int    C;
            int    K;
            int    stride;
            int    pad;
        } dw;
        struct {
            float *weight;      /* [Co, Ci] row-major: pw_w[oc*Ci + ic] */
            float *bias;
            int    Ci;
            int    Co;
        } pw;
        struct {
            float *gamma;
            float *beta;
            float *mean;        /* running mean (eval) or batch mean (train) */
            float *var;         /* running var  (eval) or batch var  (train) */
            int    C;           /* per-channel count (= out_size / out_len) */
            bool   training;     /* true=train, false=eval */
        } bn;
        struct {
            float *weight;
            float *bias;
            int    Ci;
            int    Co;
        } fc;
    } p;

    /* --- Shape --- */
    int in_len;
    int out_len;
    int in_size;
    int out_size;

    /* --- Runtime buffers (由 sww_runtime_init 填充指针) --- */
    sww_layer_runtime_t rt;
} sww_layer_t;

typedef struct {
    sww_layer_t *layers;
    int          num_layers;

    /* 权重指针: 全部指向 PSRAM 里的副本 */
    float       *weights_psram;
    size_t       weights_total_bytes;

    /* gradient (与 weights 同顺序, 由 sww_runtime_init 分配) */
    float       *gradients_psram;

    /* Adam states (训练 only, 由 sww_runtime_init 分配) */
    float       *adam_m;
    float       *adam_v;
} sww_model_graph_t;

extern sww_model_graph_t g_sww_model;

/* API ---------------------------------------------------------- */

/* 1. memcpy const float 权重 (.rodata) → PSRAM
 * 2. 填充 g_sww_model.layers[] 指针表 (weight/gamma/beta 等)
 * 失败时已分配的资源会被全部释放. */
esp_err_t sww_model_loader_init(void);

/* 释放权重 + layers 数组 (注意: gradients_psram / adam_m/v 由 runtime 管) */
void sww_model_loader_deinit(void);

/* debug 打印 */
void sww_model_dump_info(void);

#endif /* SWW_MODEL_LOADER_H */
