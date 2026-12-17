#include "sww_dataset_loader.h"
#include "sww_config.h"

#include <string.h>
#include <inttypes.h>
#include "esp_log.h"
#include "esp_partition.h"

static const char *TAG = "sww_dataset_loader";

#if !SWW_DEBUG_VERBOSE
#undef  ESP_LOGI
#define ESP_LOGI( tag, fmt, ... )   do { } while (0)
#endif

sww_dataset_t g_ds_train = {0};
sww_dataset_t g_ds_val   = {0};
sww_dataset_t g_ds_test  = {0};

/* Mmap handles for each dataset partition */
static esp_partition_mmap_handle_t g_mmap_train = 0;
static esp_partition_mmap_handle_t g_mmap_val   = 0;
static esp_partition_mmap_handle_t g_mmap_test  = 0;

/* ============================================================
 * Internal: mmap a dataset partition and parse its header
 * ============================================================ */

static esp_err_t load_partition(
    sww_dataset_t *ds,
    esp_partition_mmap_handle_t *out_handle,
    const char *part_name)
{
    if (!ds || !out_handle || !part_name) {
        return ESP_ERR_INVALID_ARG;
    }

    if (*out_handle != 0) {
        return ESP_ERR_INVALID_STATE;
    }

    memset(ds, 0, sizeof(*ds));

    const esp_partition_t *part =
        esp_partition_find_first(
            ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, part_name);

    if (!part) {
        ESP_LOGE(TAG, "partition '%s' not found", part_name);
        return ESP_ERR_NOT_FOUND;
    }
    ESP_LOGI(TAG, "found '%s' address=0x%lx subtype=0x%02X size=%lu",
             part_name, (unsigned long)part->address, (unsigned)part->subtype,
             (unsigned long)part->size);

    if (part->size < SWW_DATASET_HEADER_SIZE) {
        ESP_LOGE(TAG, "partition size %lu < header size %d",
                 (unsigned long)part->size, SWW_DATASET_HEADER_SIZE);
        return ESP_ERR_INVALID_SIZE;
    }

    const void *flash_ptr = NULL;

    esp_err_t err = esp_partition_mmap(
        part, 0, part->size,
        ESP_PARTITION_MMAP_DATA,
        &flash_ptr, out_handle);

    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_partition_mmap failed: %s (0x%x)",
                 esp_err_to_name(err), (unsigned)err);
        return err;
    }

    ESP_LOGI(TAG, "mmap OK, flash_ptr=%p", flash_ptr);

    const sww_dataset_header_t *hdr =
        (const sww_dataset_header_t *)flash_ptr;

    ESP_LOGI(TAG, "mmap header: magic=0x%08" PRIX32 " samples=%lu T=%lu F=%lu C=%lu off=0x%lX",
             hdr->magic,
             (unsigned long)hdr->num_samples,
             (unsigned long)hdr->time_frames,
             (unsigned long)hdr->num_features,
             (unsigned long)hdr->num_classes,
             (unsigned long)hdr->offset_labels);

    // Validate magic header
    if (hdr->magic != SWW_DATASET_MAGIC) {
        ESP_LOGE(TAG, "magic mismatch: got 0x%08" PRIX32 " expected 0x%08X",
                 hdr->magic, SWW_DATASET_MAGIC);
        err = ESP_ERR_INVALID_RESPONSE;
        goto fail;
    }

    // Validate tensor dimensions
    if (hdr->num_features != NUM_MEL_BINS ||
        hdr->time_frames != NUM_FRAMES ||
        hdr->num_samples == 0 ||
        hdr->num_classes == 0) {
        ESP_LOGE(TAG, "shape mismatch: got F=%lu T=%lu N=%lu C=%lu expected F=%d T=%d N>0 C>0",
                 (unsigned long)hdr->num_features,
                 (unsigned long)hdr->time_frames,
                 (unsigned long)hdr->num_samples,
                 (unsigned long)hdr->num_classes,
                 NUM_MEL_BINS, NUM_FRAMES);
        err = ESP_ERR_INVALID_SIZE;
        goto fail;
    }

    uint64_t feature_bytes =
        (uint64_t)hdr->num_samples * hdr->time_frames *
        hdr->num_features * sizeof(float);
    uint64_t label_bytes = hdr->num_samples;
    uint64_t feature_end = (uint64_t)SWW_DATASET_HEADER_SIZE + feature_bytes;
    uint64_t label_end   = (uint64_t)hdr->offset_labels + label_bytes;

    ESP_LOGI(TAG, "boundary: feat_bytes=%llu label_bytes=%llu "
             "feat_end=0x%llX label_end=0x%llX part_size=0x%lX",
             (unsigned long long)feature_bytes,
             (unsigned long long)label_bytes,
             (unsigned long long)feature_end,
             (unsigned long long)label_end,
             (unsigned long)part->size);

    if (feature_end > hdr->offset_labels ||
        hdr->offset_labels < SWW_DATASET_HEADER_SIZE ||
        label_end > part->size) {
        ESP_LOGE(TAG, "boundary FAILED: feature>off? %d  off<hdr? %d  label>size? %d",
                 feature_end > hdr->offset_labels,
                 hdr->offset_labels < SWW_DATASET_HEADER_SIZE,
                 label_end > part->size);
        err = ESP_ERR_INVALID_SIZE;
        goto fail;
    }

    ds->num_samples  = hdr->num_samples;
    ds->time_frames  = hdr->time_frames;
    ds->num_features = hdr->num_features;
    ds->num_classes  = hdr->num_classes;
    ds->features =
        (const float *)((const uint8_t *)flash_ptr + SWW_DATASET_HEADER_SIZE);
    ds->labels =
        (const uint8_t *)flash_ptr + hdr->offset_labels;
    ds->total_bytes = part->size;

    ESP_LOGI(TAG, "%s loaded: %" PRIu32 " samples",
             part_name, ds->num_samples);

    return ESP_OK;

fail:
    esp_partition_munmap(*out_handle);
    *out_handle = 0;
    memset(ds, 0, sizeof(*ds));
    return err;
}

/* ============================================================
 * Public loaders for train, val, and test partitions
 * ============================================================ */

esp_err_t sww_dataset_load_train(void)
{
    return load_partition(&g_ds_train, &g_mmap_train, "ds_train");
}

esp_err_t sww_dataset_load_val(void)
{
    return load_partition(&g_ds_val, &g_mmap_val, "ds_val");
}

esp_err_t sww_dataset_load_test(void)
{
    return load_partition(&g_ds_test, &g_mmap_test, "ds_test");
}

/* ============================================================
 * Unmap all dataset partitions
 * ============================================================ */

void sww_dataset_unload_all(void)
{
    if (g_mmap_train) { esp_partition_munmap(g_mmap_train); g_mmap_train = 0; memset(&g_ds_train, 0, sizeof(g_ds_train)); }
    if (g_mmap_val)   { esp_partition_munmap(g_mmap_val);   g_mmap_val   = 0; memset(&g_ds_val,   0, sizeof(g_ds_val)); }
    if (g_mmap_test)  { esp_partition_munmap(g_mmap_test);  g_mmap_test  = 0; memset(&g_ds_test,  0, sizeof(g_ds_test)); }
    ESP_LOGI(TAG, "all datasets unloaded");
}
