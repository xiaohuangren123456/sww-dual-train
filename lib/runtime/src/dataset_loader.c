#include "dataset_loader.h"
#define DATASET_SAMPLE_COUNT 120
static const char *TAG = "dataset_loader";
static const dataset_sample_t *g_samples = NULL;
static esp_partition_mmap_handle_t g_mmap_handle;

esp_err_t dataset_loader_init(void)
{
    const esp_partition_t *part =
        esp_partition_find_first(
            ESP_PARTITION_TYPE_DATA,
            0x42,
            DATASET_NAME
        );

    if (!part) {
        ESP_LOGE(TAG, "dataset partition not found");
        return ESP_ERR_NOT_FOUND;
    }
    size_t dataset_bytes = DATASET_SAMPLE_COUNT * sizeof(dataset_sample_t);
    esp_err_t err = esp_partition_mmap(
        part,
        0,
        dataset_bytes,
        ESP_PARTITION_MMAP_DATA,
        (const void **)&g_samples,
        &g_mmap_handle
    );
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "mmap failed: %s", esp_err_to_name(err));
        return err;
    }
    return ESP_OK;
}

const dataset_sample_t *dataset_get_sample(size_t index)
{
    if (!g_samples || index >= DATASET_SAMPLE_COUNT) {
        return NULL;
    }
    return &g_samples[index];
}

void dataset_loader_deinit(void)
{
    if (g_samples) {
        esp_partition_munmap(g_mmap_handle);
        g_samples = NULL;
        ESP_LOGI(TAG, "Dataset unmapped");
    }
}
