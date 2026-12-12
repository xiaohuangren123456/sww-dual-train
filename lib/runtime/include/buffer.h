#ifndef BUFFER_H
#define BUFFER_H

#include <stdbool.h>
#include <string.h>
#include <stddef.h>
#include <stdint.h>
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "psram_utils.h"
#include "model_loader.h"
#include "config.h"


/* ============================================================
 * Original runtime buffers
 * ============================================================ */

typedef struct
{
    /* ========================================================
     * General tensor buffers
     * ======================================================== */
    float *buf_a;
    float *buf_b;
    float *residual;

#if ENABLE_SRAM_PARAM

    /* ========================================================
     * SRAM parameter buffers
     *
     * Reused by different layers.
     * Only the largest layer determines the allocation size.
     * ======================================================== */
    float *param_weight;
    float *param_bias;

    /* ========================================================
     * SRAM gradient buffers
     *
     * Reused by different layers.
     * Their sizes correspond to the parameter buffers.
     * ======================================================== */
    float *grad_weight;
    float *grad_bias;

    size_t max_weight_size;
    size_t max_bias_size;

#endif

} buffer_t;

/* ============================================================
 * PSRAM memory pool
 * ============================================================ */

typedef struct
{
    uint8_t *base;
    size_t size;
    size_t offset;
} mempool_t;

extern mempool_t g_psram_pool;

/* ============================================================
 * Buffer initialization / release
 * ============================================================ */

int buffer_init(buffer_t *buf);

void buffer_free(buffer_t *buf);

void *pool_alloc(
    mempool_t *pool,
    size_t size,
    const char *tag);

/* ============================================================
 * SRAM parameter / gradient transfer
 * ============================================================ */

/*
 * Load current layer parameters.
 *
 * Normal mode:
 *     return pointers to model parameters.
 *
 * SRAM mode:
 *     copy the current layer parameters into reusable SRAM
 *     buffers and return pointers to those buffers.
 */
int buffer_load_layer_params(
    buffer_t *buf,
    layer_t *layer,
    float **weight,
    float **bias);

/*
 * Get current layer gradient buffers.
 *
 * Normal mode:
 *     return pointers to the layer's persistent gradients.
 *
 * SRAM mode:
 *     return pointers to reusable SRAM gradient buffers.
 *
 * No gradient is copied back to PSRAM.
 */
int buffer_get_layer_gradients(
    buffer_t *buf,
    layer_t *layer,
    float **w_grad,
    float **b_grad);

#endif