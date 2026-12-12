#include "model_loader.h"

static const char *TAG = "model_loader";

void *psram_base = NULL;
size_t model_size = 0;
static layer_t model_layers[MAX_PROFILE_LAYERS];

model_graph_t g_model_graph =
    {
        .layers = model_layers,
        .num_layers = 0,
};

esp_err_t model_loader_init(void)
{
    const esp_partition_t *part =
        esp_partition_find_first(
            ESP_PARTITION_TYPE_DATA,
            0x40,
            "model");
    if (!part)
    {
        ESP_LOGE(TAG, "model partition not found");
        return ESP_FAIL;
    }
    const void *flash_ptr;
    esp_partition_mmap_handle_t handle;
    esp_err_t err =
        esp_partition_mmap(
            part,
            0,
            part->size,
            ESP_PARTITION_MMAP_DATA,
            &flash_ptr,
            &handle);
    if (err != ESP_OK)
    {
        ESP_LOGE(TAG, "mmap failed");
        return err;
    }

    const uint8_t *base = (const uint8_t *)flash_ptr;
    const uint8_t *p = base;
    char magic[8];
    memcpy(magic, p, 8);
    p += 8;
    uint32_t version = *(uint32_t *)p;
    p += 4;
    uint32_t num_layers = *(uint32_t *)p;
    p += 4;
    uint32_t graph_size = *(uint32_t *)p;
    p += 4;
    uint32_t data_size = *(uint32_t *)p;
    p += 4;
    if (memcmp(magic, "MBV2ESP\0", 8) != 0)
    {
        ESP_LOGE(TAG, "invalid model format");
        return ESP_FAIL;
    }
    // ESP_LOGI(TAG, "model version : %" PRIu32, version);
    // ESP_LOGI(TAG, "num layers    : %" PRIu32, num_layers);
    // ESP_LOGI(TAG, "graph size    : %" PRIu32, graph_size);
    // ESP_LOGI(TAG, "param size    : %" PRIu32, data_size);
    size_t graph_base = HEADER_SIZE;
    layer_graph_t *graph = (layer_graph_t *)(base + graph_base);
    size_t data_base = (graph_base + graph_size + (ALIGN - 1)) & ~(ALIGN - 1);
    psram_base = psram_malloc(data_size);
    if (!psram_base)
    {
        ESP_LOGE(TAG, "psram alloc failed");
        return ESP_ERR_NO_MEM;
    }
    memcpy(psram_base, base + data_base, data_size);
    model_size = data_size;
    g_model_graph.num_layers = num_layers;

    for (uint32_t i = 0; i < num_layers; i++)
    {
        layer_graph_t *lg = &graph[i];
        layer_t *l = &model_layers[i];
        memset(l, 0, sizeof(layer_t));
        l->type = (layer_type_t)lg->type;
        l->name = strdup(lg->name);
        l->in_len = lg->param[0];
        l->rt.save_residual = false;

        if (i + 5 < num_layers)
        {
            layer_graph_t *n1 = &graph[i + 1];
            layer_graph_t *n2 = &graph[i + 2];
            layer_graph_t *n3 = &graph[i + 3];
            layer_graph_t *n4 = &graph[i + 4];
            layer_graph_t *n5 = &graph[i + 5];
            bool is_residual =
                (lg->type == OP_PW) &&
                (n1->type == OP_RELU6) &&
                (n2->type == OP_DW) &&
                (n3->type == OP_RELU6) &&
                (n4->type == OP_PW) &&
                (n5->type == OP_ADD);
            if (is_residual)
            {
                l->rt.save_residual = true;
            }
        }
        if (l->type == OP_CONV ||
            l->type == OP_PW)
        {
            l->param.conv.in_ch = lg->param[1];
            l->param.conv.out_ch = lg->param[2];
            l->param.conv.kernel = lg->param[3];
            l->param.conv.stride = lg->param[4];
            l->in_size = l->in_len * l->param.conv.in_ch;
            l->out_len = (l->in_len + l->param.conv.stride - 1) / l->param.conv.stride;
            l->out_size = l->out_len * l->param.conv.out_ch;
            l->param.conv.weight = (float *)((uint8_t *)psram_base + lg->offsets[0]);
            l->param.conv.bias = (float *)((uint8_t *)psram_base + lg->offsets[1]);
        }
        else if (l->type == OP_DW)
        {
            l->param.dw.channels = lg->param[1];
            l->param.dw.kernel = lg->param[2];
            l->param.dw.stride = lg->param[3];
            l->in_size = l->in_len * l->param.dw.channels;
            l->out_len = (l->in_len + l->param.dw.stride - 1) / l->param.dw.stride;
            l->out_size = l->out_len * l->param.dw.channels;
            l->param.dw.weight = (float *)((uint8_t *)psram_base + lg->offsets[0]);
            l->param.dw.bias = (float *)((uint8_t *)psram_base + lg->offsets[1]);
        }
        else if (l->type == OP_RELU6)
        {
            l->param.relu.channels = lg->param[1];
            l->in_size = l->in_len * l->param.relu.channels;
            l->out_len = l->in_len;
            l->out_size = l->out_len * l->param.relu.channels;
        }
        else if (l->type == OP_ADD)
        {
            l->param.add.channels = lg->param[1];
            l->in_size = l->in_len * l->param.add.channels;
            l->out_len = l->in_len;
            l->out_size = l->out_len * l->param.add.channels;
        }
        else if (l->type == OP_GAP)
        {
            l->param.gap.channels = lg->param[1];
            l->in_size = l->in_len * l->param.gap.channels;
            l->out_len = 1;
            l->out_size = l->param.gap.channels;
        }
        else if (l->type == OP_FC)
        {
            l->param.fc.in_ch = lg->param[0];
            l->param.fc.out_ch = lg->param[1];
            l->in_len = 1;
            l->in_size = l->param.fc.in_ch;
            l->out_len = 1;
            l->out_size = l->param.fc.out_ch;
            l->param.fc.weight = (float *)((uint8_t *)psram_base + lg->offsets[0]);
            l->param.fc.bias = (float *)((uint8_t *)psram_base + lg->offsets[1]);
        }
        else
        {
            ESP_LOGW(TAG, "unknown layer type %d", l->type);
        }
        // ESP_LOGI(
        //     TAG,
        //     "[%02" PRIu32 "] %-8s type=%d in_len=%d out_len=%d out_size=%d",
        //     i,
        //     l->name,
        //     l->type,
        //     l->in_len,
        //     l->out_len,
        //     l->out_size
        // );
    }
    // ESP_LOGI(TAG, "model load done");
    return ESP_OK;
}

void model_loader_deinit(void)
{
    for (int i = 0;
         i < g_model_graph.num_layers;
         i++)
    {
        if (g_model_graph.layers[i].name)
        {
            free((void *)g_model_graph.layers[i].name);
            g_model_graph.layers[i].name = NULL;
        }
    }

    if (psram_base)
    {
        psram_free(psram_base);
        psram_base = NULL;
    }
    model_size = 0;
    g_model_graph.num_layers = 0;
    ESP_LOGI(TAG, "model freed");
}