#ifndef MODEL_BACKWARD_H
#define MODEL_BACKWARD_H

#include "buffer.h"
#include "esp_partition.h"
#include <stdbool.h>
#include "dual_backward.h"
#include "backward.h"
#include "model_loader.h"
#include "esp_log.h"
#include <string.h>
#include "config.h"
#include "base.h"

/* ============================================================
 * Backward profiling
 * ============================================================ */

typedef struct
{
    char name[MAX_PROFILE_NAME_LEN];

    uint64_t weight_us;
    uint64_t input_us;
    uint64_t total_us;

    uint64_t core0_weight_us;
    uint64_t core1_weight_us;

    uint64_t core0_input_us;
    uint64_t core1_input_us;

    uint64_t weight_sync_us;
    uint64_t input_sync_us;

} layer_backward_profile_t;

typedef struct
{
    layer_backward_profile_t layers[MAX_PROFILE_LAYERS];

    int num_layers;

    uint64_t total_us;

} model_backward_profile_t;

const model_backward_profile_t *
model_backward_get_profile(void);

void model_backward_run(
    buffer_t *buf,
    const float *output,
    int label);

#endif