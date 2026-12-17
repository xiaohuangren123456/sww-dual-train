#ifndef SWW_RUNTIME_H
#define SWW_RUNTIME_H

#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"
#include "sww_config.h"
#include "sww_model_loader.h"

typedef struct {
    /* Ping-pong buffers in internal SRAM shared across forward and backward */
    float *ping_pong_A;
    float *ping_pong_B;
    int    ping_pong_size;      /* Element count per ping-pong buffer */
    int    ping_pong_which;     /* Active buffer index (0=A, 1=B) */

    /* Per-layer saved inputs pool for backward pass */
    float *saved_inputs_pool;

    /* Gradients buffer matching weights_psram layout 1:1 */
    float *gradients_pool;

    /* Per-channel 1/sqrt(var + eps) cache for BN backward */
    float *bn_invstd_pool;

#if SWW_SRAM_STAGE
    /* Reusable internal SRAM staging buffers for per-layer compute */
    float *sram_w_buf;
    float *sram_g_buf;
    float *sram_act_buf;
    size_t sram_w_bytes;
    size_t sram_g_bytes;
    size_t sram_act_bytes;
#endif

    /* Allocated byte sizes */
    size_t total_saved_inputs_bytes;
    size_t total_gradients_bytes;
    size_t total_runtime_bytes;

    /* Peak internal SRAM usage after init */
    size_t peak_internal_bytes;
} sww_runtime_t;

extern sww_runtime_t g_sww_runtime;

/* Allocate all runtime buffers and bind per-layer rt pointers */
esp_err_t sww_runtime_init(sww_model_graph_t *model);

/* Free all runtime buffers and clear model->gradients_psram */
void      sww_runtime_deinit(void);

/* Forward flow helpers */
void sww_runtime_forward_start(const float *input_sample, int input_len);
void sww_runtime_forward_end_layer(int layer_idx);

/* Backward flow setup: clears ping-pong buffers and writes dlogits */
void sww_runtime_backward_start(float *dlogits);

/* Print SRAM/PSRAM allocation summary */
void sww_runtime_dump_info(void);

#endif /* SWW_RUNTIME_H */
