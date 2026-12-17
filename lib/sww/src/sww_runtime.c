#include "sww_runtime.h"
#include "sww_config.h"
#include "sww_model.h"
#include "sww_layout.h"

#include <string.h>
#include "esp_log.h"
#include "esp_heap_caps.h"

static const char *TAG = "sww_runtime";

/* File-local verbose log control (see SWW_DEBUG_VERBOSE in sww_config.h) */
#if !SWW_DEBUG_VERBOSE
#undef  ESP_LOGI
#define ESP_LOGI( tag, fmt, ... )   do { } while (0)
#endif

sww_runtime_t g_sww_runtime;

/* ============================================================
 * Internal: free all allocated runtime pools and reset pointers
 * ============================================================ */
static void runtime_release_all(void)
{
    sww_runtime_t *rt = &g_sww_runtime;

    if (rt->ping_pong_A)        { heap_caps_free(rt->ping_pong_A);        rt->ping_pong_A = NULL; }
    if (rt->ping_pong_B)        { heap_caps_free(rt->ping_pong_B);        rt->ping_pong_B = NULL; }
    if (rt->saved_inputs_pool)  { heap_caps_free(rt->saved_inputs_pool);  rt->saved_inputs_pool = NULL; }
    if (rt->gradients_pool)     { heap_caps_free(rt->gradients_pool);     rt->gradients_pool = NULL; }
    if (rt->bn_invstd_pool)     { heap_caps_free(rt->bn_invstd_pool);     rt->bn_invstd_pool = NULL; }
#if SWW_SRAM_STAGE
    if (rt->sram_w_buf)         { heap_caps_free(rt->sram_w_buf);         rt->sram_w_buf = NULL; }
    if (rt->sram_g_buf)         { heap_caps_free(rt->sram_g_buf);         rt->sram_g_buf = NULL; }
    if (rt->sram_act_buf)       { heap_caps_free(rt->sram_act_buf);       rt->sram_act_buf = NULL; }
#endif

    if (g_sww_model.gradients_psram)    { g_sww_model.gradients_psram    = NULL; }

    if (g_sww_model.layers) {
        for (int i = 0; i < g_sww_model.num_layers; i++) {
            g_sww_model.layers[i].rt.input        = NULL;
            g_sww_model.layers[i].rt.bn_invstd    = NULL;
        }
    }
}

/* ============================================================
 * Runtime initialization
 * ============================================================ */

esp_err_t sww_runtime_init(sww_model_graph_t *model)
{
    ESP_LOGI(TAG, "=== sww_runtime_init ===");

    /* --- Parameter checks --- */
    if (!model || !model->layers || model->num_layers <= 0) {
        ESP_LOGE(TAG, "invalid model pointer");
        return ESP_ERR_INVALID_ARG;
    }
    if (!model->weights_psram || model->weights_total_bytes == 0) {
        ESP_LOGE(TAG, "model weights not loaded (call model_loader_init first)");
        return ESP_ERR_INVALID_STATE;
    }

    /* --- Idempotency guard --- */
    if (g_sww_runtime.ping_pong_A || g_sww_runtime.saved_inputs_pool) {
        ESP_LOGW(TAG, "runtime already initialized, deinit first");
        sww_runtime_deinit();
    }

    memset(&g_sww_runtime, 0, sizeof(g_sww_runtime));

    /* ---------- Phase 1: Compute pool sizes & validate layer chain ---------- */
    int num_layers = model->num_layers;

    /* Temporary offset array in internal SRAM */
    typedef struct { size_t saved_off; } layer_offset_t;
    layer_offset_t *offsets = heap_caps_malloc(num_layers * sizeof(layer_offset_t),
                                                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!offsets) {
        ESP_LOGE(TAG, "tmp offsets alloc failed (should never happen)");
        return ESP_ERR_NO_MEM;
    }

    size_t saved_total     = 0;  /* Sum of in_size across all layers (floats) */
    size_t bn_invstd_total = 0;  /* Sum of C across all BN layers (floats) */
    int    num_bn_layers   = 0;
    int    max_out         = 0;
#if SWW_SRAM_STAGE
    size_t max_w_elems     = 0;
    size_t max_g_elems     = 0;
#endif

    for (int i = 0; i < num_layers; i++) {
        sww_layer_t *l = &model->layers[i];

        offsets[i].saved_off = saved_total;

        saved_total += (size_t)l->in_size;
        if (l->type == OP_BN) {
            bn_invstd_total += (size_t)l->p.bn.C;
            num_bn_layers++;
        }

        if (l->out_size > max_out) max_out = l->out_size;
#if SWW_SRAM_STAGE
        size_t w_elems = 0, g_elems = 0;
        switch (l->type) {
        case OP_DW: w_elems = (size_t)l->p.dw.C * l->p.dw.K; g_elems = w_elems; break;
        case OP_PW: w_elems = (size_t)l->p.pw.Ci * l->p.pw.Co; g_elems = w_elems; break;
        case OP_BN: w_elems = (size_t)l->p.bn.C * 5; g_elems = (size_t)l->p.bn.C * 2; break;
        case OP_FC: w_elems = (size_t)l->p.fc.Ci * l->p.fc.Co + l->p.fc.Co; g_elems = w_elems; break;
        default: break;
        }
        if (w_elems > max_w_elems) max_w_elems = w_elems;
        if (g_elems > max_g_elems) max_g_elems = g_elems;
#endif

        ESP_LOGI(TAG, "  [%2d] %-8s type=%-4d in=%-6d out=%-6d",
                 i, l->name, (int)l->type, l->in_size, l->out_size);
    }

    /* --- Layer dimension chain validation --- */
    bool chain_ok = true;

    if (model->layers[0].in_size != INPUT_LEN) {
        ESP_LOGE(TAG, "CHECK FAIL: layer[0].in_size=%d != INPUT_LEN=%d",
                 model->layers[0].in_size, INPUT_LEN);
        chain_ok = false;
    }

    if (model->layers[num_layers - 1].out_size != NUM_CLASSES) {
        ESP_LOGE(TAG, "CHECK FAIL: last_layer.out_size=%d != NUM_CLASSES=%d",
                 model->layers[num_layers - 1].out_size, NUM_CLASSES);
        chain_ok = false;
    }

    for (int i = 0; i < num_layers - 1; i++) {
        if (model->layers[i].out_size != model->layers[i + 1].in_size) {
            ESP_LOGE(TAG, "CHECK FAIL: layer[%d].out_size=%d != layer[%d].in_size=%d",
                     i, model->layers[i].out_size,
                     i + 1, model->layers[i + 1].in_size);
            chain_ok = false;
        }
    }

    if (!chain_ok) {
        ESP_LOGE(TAG, "dimension chain check failed, abort");
        heap_caps_free(offsets);
        return ESP_ERR_INVALID_SIZE;
    }
    ESP_LOGI(TAG, "dimension chain check OK");

    /* --- Compute byte sizes --- */
    size_t pp_bytes        = (size_t)max_out    * sizeof(float);
    size_t saved_bytes     = saved_total        * sizeof(float);
    size_t bn_invstd_bytes = bn_invstd_total    * sizeof(float);
#if SWW_SRAM_STAGE
    size_t grad_bytes      = 0;
    size_t sram_w_bytes    = max_w_elems        * sizeof(float);
    size_t sram_g_bytes    = max_g_elems        * sizeof(float);
    size_t sram_act_bytes  = pp_bytes;
    size_t runtime_bytes   = pp_bytes * 2 + saved_bytes
                           + bn_invstd_bytes
                           + sram_w_bytes + sram_g_bytes + sram_act_bytes;
#else
    size_t grad_bytes      = model->weights_total_bytes;
    size_t runtime_bytes   = pp_bytes * 2 + saved_bytes
                           + bn_invstd_bytes
                           + grad_bytes;
#endif

    ESP_LOGI(TAG, "Phase1 totals:");
    ESP_LOGI(TAG, "  pingpong each   : %d floats = %lu bytes",
             max_out, (unsigned long)pp_bytes);
    ESP_LOGI(TAG, "  saved_inputs    : %lu floats = %lu bytes",
             (unsigned long)saved_total, (unsigned long)saved_bytes);
    ESP_LOGI(TAG, "  bn_invstd       : %lu floats = %lu bytes  (%lu BN layers)",
             (unsigned long)bn_invstd_total, (unsigned long)bn_invstd_bytes,
             (unsigned long)num_bn_layers);
    ESP_LOGI(TAG, "  gradients       : %lu bytes (weights_total_bytes)",
             (unsigned long)grad_bytes);
    ESP_LOGI(TAG, "  runtime TOTAL   : %lu bytes (%.1f KB)",
             (unsigned long)runtime_bytes, runtime_bytes / 1024.0f);

    /* ---------- Phase 2: Allocate buffers ---------- */

    /* Internal SRAM ping-pong buffers */
    multi_heap_info_t internal_before;
    heap_caps_get_info(&internal_before, MALLOC_CAP_INTERNAL);
    ESP_LOGI(TAG, "Internal SRAM before alloc: free=%lu, max_contig=%lu",
             (unsigned long)internal_before.total_free_bytes,
             (unsigned long)internal_before.largest_free_block);

    g_sww_runtime.ping_pong_A = heap_caps_aligned_alloc(16, pp_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_sww_runtime.ping_pong_A) {
        multi_heap_info_t info;
        heap_caps_get_info(&info, MALLOC_CAP_INTERNAL);
        ESP_LOGE(TAG, "ping_pong_A SRAM alloc FAILED: need %lu bytes, "
                      "free=%lu, max_contig=%lu",
                 (unsigned long)pp_bytes,
                 (unsigned long)info.total_free_bytes,
                 (unsigned long)info.largest_free_block);
        heap_caps_free(offsets);
        return ESP_ERR_NO_MEM;
    }

    g_sww_runtime.ping_pong_B = heap_caps_aligned_alloc(16, pp_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_sww_runtime.ping_pong_B) {
        multi_heap_info_t info;
        heap_caps_get_info(&info, MALLOC_CAP_INTERNAL);
        ESP_LOGE(TAG, "ping_pong_B SRAM alloc FAILED: need %lu bytes, "
                      "free=%lu, max_contig=%lu",
                 (unsigned long)pp_bytes,
                 (unsigned long)info.total_free_bytes,
                 (unsigned long)info.largest_free_block);
        goto fail;
    }

#if SWW_SRAM_STAGE
    g_sww_runtime.sram_w_buf = heap_caps_aligned_alloc(16, sram_w_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_sww_runtime.sram_g_buf = heap_caps_aligned_alloc(16, sram_g_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    g_sww_runtime.sram_act_buf = heap_caps_aligned_alloc(16, sram_act_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!g_sww_runtime.sram_w_buf || !g_sww_runtime.sram_g_buf || !g_sww_runtime.sram_act_buf) {
        ESP_LOGE(TAG, "SRAM staging alloc FAILED (w=%lu, g=%lu, act=%lu)",
                 (unsigned long)sram_w_bytes, (unsigned long)sram_g_bytes,
                 (unsigned long)sram_act_bytes);
        goto fail;
    }
    g_sww_runtime.sram_w_bytes   = sram_w_bytes;
    g_sww_runtime.sram_g_bytes   = sram_g_bytes;
    g_sww_runtime.sram_act_bytes = sram_act_bytes;
#endif

    multi_heap_info_t internal_after;
    heap_caps_get_info(&internal_after, MALLOC_CAP_INTERNAL);
    g_sww_runtime.peak_internal_bytes = internal_after.total_allocated_bytes;
    ESP_LOGI(TAG, "Internal SRAM after pingpong: used=%lu, free=%lu, max_contig=%lu",
             (unsigned long)internal_after.total_allocated_bytes,
             (unsigned long)internal_after.total_free_bytes,
             (unsigned long)internal_after.largest_free_block);

    /* PSRAM pools */
    g_sww_runtime.saved_inputs_pool = heap_caps_malloc(saved_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.saved_inputs_pool) {
        ESP_LOGE(TAG, "saved_inputs_pool PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.saved_inputs_pool, 0, saved_bytes);

#if !SWW_SRAM_STAGE
    g_sww_runtime.gradients_pool = heap_caps_malloc(grad_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.gradients_pool) {
        ESP_LOGE(TAG, "gradients_pool PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.gradients_pool, 0, grad_bytes);
#endif

    /* Record pool sizes */
    g_sww_runtime.ping_pong_size           = max_out;
    g_sww_runtime.total_saved_inputs_bytes = saved_bytes;
    g_sww_runtime.total_gradients_bytes    = grad_bytes;
    g_sww_runtime.total_runtime_bytes      = runtime_bytes;

    /* ---------- Phase 3: Bind per-layer runtime pointers ---------- */

    if (bn_invstd_total > 0) {
        float *bn_invstd_pool = heap_caps_calloc(
            bn_invstd_total, sizeof(float), MALLOC_CAP_SPIRAM);
        if (!bn_invstd_pool) {
            ESP_LOGE(TAG, "bn_invstd_pool alloc failed");
            goto fail;
        }
        g_sww_runtime.bn_invstd_pool = bn_invstd_pool;
    }

    for (int i = 0; i < num_layers; i++) {
        sww_layer_t *l = &model->layers[i];

        l->rt.input = g_sww_runtime.saved_inputs_pool + offsets[i].saved_off;

        if (l->type == OP_BN && g_sww_runtime.bn_invstd_pool) {
            size_t off = 0;
            for (int j = 0; j <= i; j++) {
                if (model->layers[j].type == OP_BN && j < i)
                    off += model->layers[j].p.bn.C;
            }
            l->rt.bn_invstd = g_sww_runtime.bn_invstd_pool + off;
        } else {
            l->rt.bn_invstd = NULL;
        }

        l->rt.output = g_sww_runtime.ping_pong_A;
    }

    /* ---------- Phase 4: Expose gradients pool to model graph ---------- */
    model->gradients_psram = g_sww_runtime.gradients_pool;

    heap_caps_free(offsets);

    sww_runtime_dump_info();
    return ESP_OK;

fail:
    ESP_LOGE(TAG, "runtime init failed at Phase 2");
    runtime_release_all();
    memset(&g_sww_runtime, 0, sizeof(g_sww_runtime));
    heap_caps_free(offsets);
    return ESP_ERR_NO_MEM;
}

/* ============================================================
 * Forward start: stage sample into layer 0 saved_input & reset ping-pong
 * ============================================================ */

void sww_runtime_forward_start(const float *input_sample, int input_len)
{
    sww_runtime_t *rt = &g_sww_runtime;
    sww_model_graph_t *m = &g_sww_model;

    /* Rearrange [T, C] input sample to channel-first [C, T] into layer 0 saved_input */
    (void)input_len;
    sww_layout_rearrange_TC_to_CT(input_sample, m->layers[0].rt.input,
                                  NUM_FRAMES, NUM_MEL_BINS);

    /* Layer 0 writes to ping_pong_B; subsequent layers alternate B <-> A */
    m->layers[0].rt.output = rt->ping_pong_B;

    rt->ping_pong_which = 1;
}

/* ============================================================
 * Forward end-of-layer: flip ping-pong output buffer for next layer
 * Must be called after layer_idx forward and before layer_idx+1 forward.
 * ============================================================ */

void sww_runtime_forward_end_layer(int layer_idx)
{
    sww_runtime_t *rt = &g_sww_runtime;
    sww_model_graph_t *m = &g_sww_model;

    if (layer_idx + 1 >= m->num_layers) return;

    sww_layer_t *next = &m->layers[layer_idx + 1];

    rt->ping_pong_which ^= 1;
    next->rt.output = (rt->ping_pong_which == 0)
        ? rt->ping_pong_A : rt->ping_pong_B;
}

/* ============================================================
 * Backward start: zero ping-pong buffers & seed dlogits
 * ============================================================ */

void sww_runtime_backward_start(float *dlogits /* [NUM_CLASSES] */)
{
    sww_runtime_t *rt = &g_sww_runtime;

    /* Zero both ping-pong buffers because DW backward accumulates into d_input (+=) */
    size_t pp_bytes = (size_t)rt->ping_pong_size * sizeof(float);
    memset(rt->ping_pong_A, 0, pp_bytes);
    memset(rt->ping_pong_B, 0, pp_bytes);

    /* Copy dlogits into the ping-pong buffer holding the final forward output */
    float *target = (rt->ping_pong_which == 0)
        ? rt->ping_pong_A : rt->ping_pong_B;
    memcpy(target, dlogits, NUM_CLASSES * sizeof(float));
}

/* ============================================================
 * Deinit: release all pools safely
 * ============================================================ */

void sww_runtime_deinit(void)
{
    runtime_release_all();
    memset(&g_sww_runtime, 0, sizeof(g_sww_runtime));
    ESP_LOGI(TAG, "runtime deinit done");
}

/* ============================================================
 * Dump runtime memory statistics
 * ============================================================ */

void sww_runtime_dump_info(void)
{
    sww_runtime_t *rt = &g_sww_runtime;
    sww_model_graph_t *m = &g_sww_model;

    multi_heap_info_t sram_info;
    heap_caps_get_info(&sram_info, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    multi_heap_info_t psram_info;
    heap_caps_get_info(&psram_info, MALLOC_CAP_SPIRAM);

    ESP_LOGI(TAG, "====================================================");
    ESP_LOGI(TAG, "           RUNTIME MEMORY REPORT                     ");
    ESP_LOGI(TAG, "====================================================");
    ESP_LOGI(TAG, "--- Internal SRAM (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) ---");
    ESP_LOGI(TAG, "  [ping_pong_A]    %-12lu bytes   ptr=%p",
             (unsigned long)(rt->ping_pong_size * sizeof(float)),
             rt->ping_pong_A);
    ESP_LOGI(TAG, "  [ping_pong_B]    %-12lu bytes   ptr=%p",
             (unsigned long)(rt->ping_pong_size * sizeof(float)),
             rt->ping_pong_B);
    ESP_LOGI(TAG, "  SRAM used        %-12lu bytes  (free=%lu, max_contig=%lu)",
             (unsigned long)sram_info.total_allocated_bytes,
             (unsigned long)sram_info.total_free_bytes,
             (unsigned long)sram_info.largest_free_block);
    ESP_LOGI(TAG, "--- PSRAM (MALLOC_CAP_SPIRAM) ---");
    ESP_LOGI(TAG, "  [weights_psram]  %-12lu bytes   ptr=%p  (model_loader)",
             (unsigned long)m->weights_total_bytes, m->weights_psram);
    ESP_LOGI(TAG, "  [saved_inputs]   %-12lu bytes   ptr=%p",
             (unsigned long)rt->total_saved_inputs_bytes, rt->saved_inputs_pool);
    ESP_LOGI(TAG, "  [gradients]      %-12lu bytes   ptr=%p",
             (unsigned long)rt->total_gradients_bytes, rt->gradients_pool);
    ESP_LOGI(TAG, "  PSRAM used       %-12lu bytes  (free=%lu, max_contig=%lu)",
             (unsigned long)psram_info.total_allocated_bytes,
             (unsigned long)psram_info.total_free_bytes,
             (unsigned long)psram_info.largest_free_block);
    ESP_LOGI(TAG, "====================================================");
    ESP_LOGI(TAG, "  runtime total    %-12lu bytes  (excl. weights)",
             (unsigned long)rt->total_runtime_bytes);
    ESP_LOGI(TAG, "  weights          %-12lu bytes",
             (unsigned long)m->weights_total_bytes);
    ESP_LOGI(TAG, "  GRAND TOTAL      %-12lu bytes  (%.1f KB)",
             (unsigned long)(rt->total_runtime_bytes + m->weights_total_bytes),
             (rt->total_runtime_bytes + m->weights_total_bytes) / 1024.0f);
    ESP_LOGI(TAG, "====================================================");
}
