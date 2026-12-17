#ifndef SWW_MODEL_LOADER_H
#define SWW_MODEL_LOADER_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"
#include "sww_config.h"

typedef struct sww_layer_runtime {
    float *input;           /* Saved input for backward (points into saved_inputs_pool) */
    float *output;          /* Layer output (points to ping_pong_A/B during forward) */

    /* Cached 1 / sqrt(var + eps) per channel for BN backward */
    float *bn_invstd;
} sww_layer_runtime_t;

typedef struct sww_layer {
    sww_layer_type_t type;
    char             name[MAX_LAYER_NAME];

    /* Forward parameters */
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
            int    Ci;
            int    Co;
        } pw;
        struct {
            float *gamma;
            float *beta;
            float *mean;        /* Running mean */
            float *var;         /* Running variance */
            int    C;           /* Per-channel count */
        } bn;
        struct {
            float *weight;
            float *bias;
            int    Ci;
            int    Co;
        } fc;
    } p;

    /* Tensor shapes */
    int in_len;
    int out_len;
    int in_size;
    int out_size;

    /* Runtime buffers (populated by sww_runtime_init) */
    sww_layer_runtime_t rt;
} sww_layer_t;

typedef struct {
    sww_layer_t *layers;
    int          num_layers;

    /* Weight pointers in PSRAM */
    float       *weights_psram;
    size_t       weights_total_bytes;

    /* Gradient buffer (same layout as weights, allocated by sww_runtime_init) */
    float       *gradients_psram;
} sww_model_graph_t;

extern sww_model_graph_t g_sww_model;

/* Copy const weights from .rodata to PSRAM and populate layer graph */
esp_err_t sww_model_loader_init(void);

/* Free PSRAM weights and layer table (gradients_psram is managed by runtime) */
void      sww_model_loader_deinit(void);

/* Print model layer table */
void sww_model_dump_info(void);

#endif /* SWW_MODEL_LOADER_H */
