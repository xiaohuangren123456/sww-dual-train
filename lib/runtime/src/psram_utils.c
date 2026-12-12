#include "psram_utils.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_psram.h"
#include <stdlib.h>

static const char *TAG = "PSRAM";

void psram_init(void)
{
    esp_err_t ret = esp_psram_init();
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "Failed to initialize PSRAM (0x%x)", ret);
        return;
    }
    size_t total = heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
    size_t free  = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    ESP_LOGI(TAG, "PSRAM initialized successfully");
    ESP_LOGI(TAG, "Total PSRAM: %zu bytes (%.2f MB)", total, total / (1024.0 * 1024.0));
    ESP_LOGI(TAG, "Free PSRAM:  %zu bytes (%.2f MB)", free, free / (1024.0 * 1024.0));
}

void* psram_malloc(size_t size)
{
    if (size == 0) return NULL;
    size = (size + 31) & ~31;
    void* ptr = heap_caps_aligned_alloc(
        32,
        size,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );
    if (!ptr) {
        ESP_LOGE(TAG, "Failed to allocate %zu bytes from PSRAM", size);
    }
    return ptr;
}

void* psram_calloc(size_t nmemb, size_t size)
{
    if (nmemb == 0 || size == 0) return NULL;
    size_t total_size = nmemb * size;
    total_size = (total_size + 31) & ~31;
    void* ptr = heap_caps_aligned_alloc(
        32,
        total_size,
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
    );

    if (ptr) {
        memset(ptr, 0, total_size);
    } else {
        ESP_LOGE(TAG, "Failed to calloc %zu bytes from PSRAM", total_size);
    }

    return ptr;
}

void psram_free(void* ptr)
{
    if (ptr) heap_caps_free(ptr);
}

size_t psram_get_total_size(void)
{
    return heap_caps_get_total_size(MALLOC_CAP_SPIRAM);
}

size_t psram_get_free_size(void)
{
    return heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
}