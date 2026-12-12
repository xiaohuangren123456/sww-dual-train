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

/* 指向 mmap 出来的 flash buffer, 直接读 */
typedef struct {
    const float   *features;   /* [num_samples * 1200] 连续 float32, mmap 直接可读 */
    const uint8_t *labels;      /* [num_samples] 连续 uint8 */
    uint32_t       num_samples;
    uint32_t       time_frames;
    uint32_t       num_features;
    uint32_t       num_classes;
    size_t         total_bytes;
} sww_dataset_t;

/* 三个全局实例, 直接调用 sww_dataset_load_train/val/test 填充 */
extern sww_dataset_t g_ds_train;
extern sww_dataset_t g_ds_val;
extern sww_dataset_t g_ds_test;

esp_err_t sww_dataset_load_train(void);
esp_err_t sww_dataset_load_val(void);
esp_err_t sww_dataset_load_test(void);
void      sww_dataset_unload_all(void);

/* 便捷: 取第 i 个样本的输入 + 标签 */
static inline const float* sww_dataset_get_input(const sww_dataset_t *ds, int i)
{
    return ds->features + i * ds->time_frames * ds->num_features;
}

static inline uint8_t sww_dataset_get_label(const sww_dataset_t *ds, int i)
{
    return ds->labels[i];
}

/* 遍历工具: 返回总数据量 bytes (mmap 范围内) */
static inline size_t sww_dataset_get_total_bytes(const sww_dataset_t *ds)
{
    return ds->total_bytes;
}

#endif /* SWW_DATASET_LOADER_H */
