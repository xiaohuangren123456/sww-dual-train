#ifndef SWW_MODEL_BACKWARD_H
#define SWW_MODEL_BACKWARD_H

#include <stdbool.h>
#include "sww_model_loader.h"

/* Per-layer backward profiling record (microseconds) */
typedef struct {
    uint64_t layer_us[32];
    uint64_t core0_us[32];
    uint64_t core1_us[32];
    int      layer_idx[32];
    int      count;
    uint64_t total_us;
} sww_bwd_profile_t;

/* Run full backward pass from dlogits; returns total wall time in us */
uint64_t sww_model_backward_run(
    const float       *dlogits,
    bool               training,
    sww_bwd_profile_t *profile);

#endif
