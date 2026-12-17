#ifndef SWW_DATASET_LOADER_H
#define SWW_DATASET_LOADER_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"
#include "sww_config.h"

#define SWW_DATASET_MAGIC       0x44535444u
#define SWW_DATASET_HEADER_SIZE 24

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t num_samples;
    uint32_t time_frames;
    uint32_t num_features;
    uint32_t num_classes;
    uint32_t offset_labels;
} sww_dataset_header_t;

/* Flash-mmap dataset view */
typedef struct {
    const float   *features;   /* [num_samples * 1200] float32 */
    const uint8_t *labels;     /* [num_samples] uint8 */
    uint32_t       num_samples;
    uint32_t       time_frames;
    uint32_t       num_features;
    uint32_t       num_classes;
    size_t         total_bytes;
} sww_dataset_t;

/* Global dataset instances populated by sww_dataset_load_train/val/test */
extern sww_dataset_t g_ds_train;
extern sww_dataset_t g_ds_val;
extern sww_dataset_t g_ds_test;

esp_err_t sww_dataset_load_train(void);
esp_err_t sww_dataset_load_val(void);
esp_err_t sww_dataset_load_test(void);
void      sww_dataset_unload_all(void);

/* Access sample i input features and label */
static inline const float* sww_dataset_get_input(const sww_dataset_t *ds, int i)
{
    return ds->features + i * ds->time_frames * ds->num_features;
}

static inline uint8_t sww_dataset_get_label(const sww_dataset_t *ds, int i)
{
    return ds->labels[i];
}

/* Total mmap size in bytes */
static inline size_t sww_dataset_get_total_bytes(const sww_dataset_t *ds)
{
    return ds->total_bytes;
}

#endif /* SWW_DATASET_LOADER_H */
