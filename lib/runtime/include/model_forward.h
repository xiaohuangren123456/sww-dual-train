#ifndef MODEL_FORWARD_H
#define MODEL_FORWARD_H

#include "buffer.h"
#include "dataset_loader.h"
#include "esp_err.h"
#include "model_loader.h"
#include <stdbool.h>
#include "forward.h"
#include "dual_forward.h"
#include "esp_log.h"
#include <string.h>
#include "config.h"

typedef struct
{
    char name[MAX_PROFILE_NAME_LEN];

    uint64_t total_us;
    uint64_t core0_us;
    uint64_t core1_us;
    uint64_t sync_us;

} layer_forward_profile_t;

typedef struct
{
    int num_layers;

    layer_forward_profile_t layers[MAX_PROFILE_LAYERS];

    uint64_t total_us;

} model_forward_profile_t;

/* ============================================================
 * Profiling
 * ============================================================ */

const model_forward_profile_t *model_forward_get_profile(void);

/* ============================================================
 * Forward execution
 * ============================================================ */

void model_forward_run(
    const float *input,
    buffer_t *buf,
    float *output);

#endif