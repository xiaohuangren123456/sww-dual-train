#ifndef DATASET_LOADER_H
#define DATASET_LOADER_H

#include <stdint.h>
#include <stddef.h>
#include "esp_err.h"
#include "esp_partition.h"
#include "esp_log.h"
#include "config.h"

typedef struct {
    int   label;
    float data[128][9];
} dataset_sample_t;

esp_err_t dataset_loader_init(void);
const dataset_sample_t *dataset_get_sample(size_t index);
void dataset_loader_deinit(void);

#endif 