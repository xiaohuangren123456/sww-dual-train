#ifndef SWW_MODEL_FORWARD_H
#define SWW_MODEL_FORWARD_H

#include <stdbool.h>
#include "sww_model_loader.h"

/* Per-layer forward profiling record (microseconds) */
typedef struct {
    uint64_t layer_us[32];   /* Layer wall-clock duration */
    uint64_t core0_us[32];   /* Core 0 compute duration (0 for single-core layers) */
    uint64_t core1_us[32];   /* Core 1 compute duration (0 for single-core layers) */
    int      layer_idx[32];  /* Forward graph layer index */
    int      count;
    uint64_t total_us;
} sww_fwd_profile_t;

/* Run full forward pass; returns total wall time in us */
uint64_t sww_model_forward_run(
    const float          *input,
    float                *logits,
    bool                  training,
    sww_fwd_profile_t    *profile);

/* Log layer output statistics (mean/std) for numerical verification */
void sww_model_forward_dump(
    int layer_idx,
    int n_elements,
    const char *label);

#endif /* SWW_MODEL_FORWARD_H */
