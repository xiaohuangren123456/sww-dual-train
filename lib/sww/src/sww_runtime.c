#include "sww_runtime.h"
#include "sww_config.h"
#include "sww_model.h"

#include <string.h>
#include "esp_log.h"
#include "esp_heap_caps.h"

static const char *TAG = "sww_runtime";

/* 本文件内部 verbose 输出控制 — 见 sww_config.h SWW_DEBUG_VERBOSE */
#if !SWW_DEBUG_VERBOSE
#undef  ESP_LOGI
#define ESP_LOGI( tag, fmt, ... )   do { } while (0)
#endif

sww_runtime_t g_sww_runtime;

/* ============================================================
 * 内部: 释放所有已知分配的块 (不管成功还是部分成功)
 * 把所有指针置 NULL, 防止悬空.
 * ============================================================ */
static void runtime_release_all(void)
{
    sww_runtime_t *rt = &g_sww_runtime;

    if (rt->ping_pong_A)        { heap_caps_free(rt->ping_pong_A);        rt->ping_pong_A = NULL; }
    if (rt->ping_pong_B)        { heap_caps_free(rt->ping_pong_B);        rt->ping_pong_B = NULL; }
    if (rt->saved_inputs_pool)  { heap_caps_free(rt->saved_inputs_pool);  rt->saved_inputs_pool = NULL; }
    if (rt->dropout_mask_pool)  { heap_caps_free(rt->dropout_mask_pool);  rt->dropout_mask_pool = NULL; }
    if (rt->gradients_pool)     { heap_caps_free(rt->gradients_pool);     rt->gradients_pool = NULL; }
    if (rt->adam_m)             { heap_caps_free(rt->adam_m);             rt->adam_m = NULL; }
    if (rt->adam_v)             { heap_caps_free(rt->adam_v);             rt->adam_v = NULL; }
    if (rt->bn_invstd_pool)     { heap_caps_free(rt->bn_invstd_pool);     rt->bn_invstd_pool = NULL; }

    /* 同步清理 model graph 里可能的引用 */
    if (g_sww_model.gradients_psram)    { g_sww_model.gradients_psram    = NULL; }
    if (g_sww_model.adam_m)             { g_sww_model.adam_m             = NULL; }
    if (g_sww_model.adam_v)             { g_sww_model.adam_v             = NULL; }

    /* 同时清掉各层 rt.input/output/dropout_mask 等指针 (但不 rt.output,
     * 因为 output 默认会在 forward_start 里重置). 这里只清我们填过的. */
    if (g_sww_model.layers) {
        for (int i = 0; i < g_sww_model.num_layers; i++) {
            g_sww_model.layers[i].rt.input        = NULL;
            g_sww_model.layers[i].rt.dropout_mask = NULL;
            g_sww_model.layers[i].rt.bn_invstd    = NULL;
        }
    }
}

/* ============================================================
 * 初始化
 * ============================================================ */

esp_err_t sww_runtime_init(sww_model_graph_t *model)
{
    ESP_LOGI(TAG, "=== sww_runtime_init ===");

    /* --- 参数校验 --- */
    if (!model || !model->layers || model->num_layers <= 0) {
        ESP_LOGE(TAG, "invalid model pointer");
        return ESP_ERR_INVALID_ARG;
    }
    if (!model->weights_psram || model->weights_total_bytes == 0) {
        ESP_LOGE(TAG, "model weights not loaded (call model_loader_init first)");
        return ESP_ERR_INVALID_STATE;
    }

    /* --- 幂等保护 --- */
    if (g_sww_runtime.ping_pong_A || g_sww_runtime.saved_inputs_pool) {
        ESP_LOGW(TAG, "runtime already initialized, deinit first");
        sww_runtime_deinit();
    }

    memset(&g_sww_runtime, 0, sizeof(g_sww_runtime));

    /* ---------- Phase 1: 遍历所有层, 计算各 pool 大小 + 尺寸链式校验 ---------- */
    int num_layers = model->num_layers;

    /* 临时 offset 数组 (内部 SRAM, 够用) */
    typedef struct { size_t saved_off; size_t mask_off; } layer_offset_t;
    layer_offset_t *offsets = heap_caps_malloc(num_layers * sizeof(layer_offset_t),
                                                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!offsets) {
        ESP_LOGE(TAG, "tmp offsets alloc failed (should never happen)");
        return ESP_ERR_NO_MEM;
    }

    size_t saved_total     = 0;  /* 每层 in_size 的累加 (floats) */
    size_t mask_total      = 0;  /* Dropout 层的 out_size 累加 (floats) — 只有 Dropout 层需要 mask */
    size_t bn_invstd_total = 0;  /* BN 层 C 值累加 (floats) — 每层 BN 需要 [C] floats */
    int    num_bn_layers   = 0;
    int    max_out         = 0;

    for (int i = 0; i < num_layers; i++) {
        sww_layer_t *l = &model->layers[i];

        offsets[i].saved_off = saved_total;
        offsets[i].mask_off  = mask_total;   /* 非 Dropout 层偏移量保留 (指针计算时用到, 但不 malloc) */

        saved_total += (size_t)l->in_size;
        if (l->type == OP_DROPOUT) {
            mask_total += (size_t)l->out_size;
        }
        if (l->type == OP_BN) {
            bn_invstd_total += (size_t)l->p.bn.C;
            num_bn_layers++;
        }

        if (l->out_size > max_out) max_out = l->out_size;

        ESP_LOGI(TAG, "  [%2d] %-8s type=%-4d in=%-6d out=%-6d",
                 i, l->name, (int)l->type, l->in_size, l->out_size);
    }

    /* --- 尺寸链式校验 --- */
    bool chain_ok = true;

    /* 首层 in_size == INPUT_LEN */
    if (model->layers[0].in_size != INPUT_LEN) {
        ESP_LOGE(TAG, "CHECK FAIL: layer[0].in_size=%d != INPUT_LEN=%d",
                 model->layers[0].in_size, INPUT_LEN);
        chain_ok = false;
    }

    /* 末层 out_size == NUM_CLASSES */
    if (model->layers[num_layers - 1].out_size != NUM_CLASSES) {
        ESP_LOGE(TAG, "CHECK FAIL: last_layer.out_size=%d != NUM_CLASSES=%d",
                 model->layers[num_layers - 1].out_size, NUM_CLASSES);
        chain_ok = false;
    }

    /* 层间: layers[i].out_size == layers[i+1].in_size */
    for (int i = 0; i < num_layers - 1; i++) {
        if (model->layers[i].out_size != model->layers[i + 1].in_size) {
            ESP_LOGE(TAG, "CHECK FAIL: layer[%d].out_size=%d != layer[%d].in_size=%d",
                     i, model->layers[i].out_size,
                     i + 1, model->layers[i + 1].in_size);
            chain_ok = false;
        }
    }

    if (!chain_ok) {
        ESP_LOGE(TAG, "尺寸链式校验失败, abort");
        heap_caps_free(offsets);
        return ESP_ERR_INVALID_SIZE;
    }
    ESP_LOGI(TAG, "尺寸链式校验 OK");

    /* --- 计算各块 bytes --- */
    size_t pp_bytes      = (size_t)max_out      * sizeof(float);
    size_t saved_bytes   = saved_total          * sizeof(float);
    size_t mask_bytes    = mask_total           * sizeof(float);   /* 只有 Dropout 层 */
    size_t bn_invstd_bytes = bn_invstd_total    * sizeof(float);   /* BN backward 用 */
    size_t grad_bytes    = model->weights_total_bytes;             /* 已是 bytes */
    size_t runtime_bytes = pp_bytes * 2 + saved_bytes + mask_bytes
                         + bn_invstd_bytes
                         + grad_bytes + grad_bytes * 2;   /* grad + adam_m + adam_v */

    ESP_LOGI(TAG, "Phase1 totals:");
    ESP_LOGI(TAG, "  pingpong each   : %d floats = %lu bytes",
             max_out, (unsigned long)pp_bytes);
    ESP_LOGI(TAG, "  saved_inputs    : %lu floats = %lu bytes",
             (unsigned long)saved_total, (unsigned long)saved_bytes);
    ESP_LOGI(TAG, "  dropout_mask    : %lu floats = %lu bytes  (only Dropout layers)",
             (unsigned long)mask_total, (unsigned long)mask_bytes);
    ESP_LOGI(TAG, "  bn_invstd       : %lu floats = %lu bytes  (%lu BN layers)",
             (unsigned long)bn_invstd_total, (unsigned long)bn_invstd_bytes,
             (unsigned long)num_bn_layers);
    ESP_LOGI(TAG, "  gradients       : %lu bytes (weights_total_bytes)",
             (unsigned long)grad_bytes);
    ESP_LOGI(TAG, "  adam m + v      : %lu bytes",
             (unsigned long)(grad_bytes * 2));
    ESP_LOGI(TAG, "  runtime TOTAL   : %lu bytes (%.1f KB)",
             (unsigned long)runtime_bytes, runtime_bytes / 1024.0f);

    /* ---------- Phase 2: 分配 ---------- */

    /* --- 先分配内部 SRAM pingpong --- */
    /* 分配前先看内部 SRAM 有多少可用, 提前报出 */
    multi_heap_info_t internal_before;
    heap_caps_get_info(&internal_before, MALLOC_CAP_INTERNAL);
    ESP_LOGI(TAG, "内部 SRAM before alloc: free=%lu, max_contig=%lu",
             (unsigned long)internal_before.total_free_bytes,
             (unsigned long)internal_before.largest_free_block);

    g_sww_runtime.ping_pong_A = heap_caps_malloc(pp_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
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

    g_sww_runtime.ping_pong_B = heap_caps_malloc(pp_bytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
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

    multi_heap_info_t internal_after;
    heap_caps_get_info(&internal_after, MALLOC_CAP_INTERNAL);
    g_sww_runtime.peak_internal_bytes = internal_after.total_allocated_bytes;
    ESP_LOGI(TAG, "内部 SRAM after pingpong: used=%lu, free=%lu, max_contig=%lu",
             (unsigned long)internal_after.total_allocated_bytes,
             (unsigned long)internal_after.total_free_bytes,
             (unsigned long)internal_after.largest_free_block);

    /* --- PSRAM 块 --- */
    g_sww_runtime.saved_inputs_pool = heap_caps_malloc(saved_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.saved_inputs_pool) {
        ESP_LOGE(TAG, "saved_inputs_pool PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.saved_inputs_pool, 0, saved_bytes);

    g_sww_runtime.dropout_mask_pool = heap_caps_malloc(mask_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.dropout_mask_pool) {
        ESP_LOGE(TAG, "dropout_mask_pool PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.dropout_mask_pool, 0, mask_bytes);

    /* gradients 和 adam: 与 weights 同数量的 floats, 直接按 bytes malloc */
    g_sww_runtime.gradients_pool = heap_caps_malloc(grad_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.gradients_pool) {
        ESP_LOGE(TAG, "gradients_pool PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.gradients_pool, 0, grad_bytes);

    g_sww_runtime.adam_m = heap_caps_malloc(grad_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.adam_m) {
        ESP_LOGE(TAG, "adam_m PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.adam_m, 0, grad_bytes);

    g_sww_runtime.adam_v = heap_caps_malloc(grad_bytes, MALLOC_CAP_SPIRAM);
    if (!g_sww_runtime.adam_v) {
        ESP_LOGE(TAG, "adam_v PSRAM alloc failed");
        goto fail;
    }
    memset(g_sww_runtime.adam_v, 0, grad_bytes);

    /* --- 真实大小统计 (所有 Phase 分配完后统一填) --- */
    g_sww_runtime.ping_pong_size          = max_out;
    g_sww_runtime.total_saved_inputs_bytes = saved_bytes;
    g_sww_runtime.total_mask_bytes         = mask_bytes;
    g_sww_runtime.total_gradients_bytes    = grad_bytes;
    g_sww_runtime.adam_elem_count          = grad_bytes / sizeof(float);  /* weights_total_bytes 是 bytes, 转 float 数 */
    /* total_runtime_bytes 在 Phase1 已算好 (含 pp×2 + saved + mask + bn_invstd + grad + adam_mv) */
    g_sww_runtime.total_runtime_bytes     = runtime_bytes;
    /* adam_m 和 adam_v 各占 grad_bytes, 合计 2*grad_bytes
     * 但 runtime_bytes 已经包含了. */

    /* ---------- Phase 3: 填充每层 rt 指针 ---------- */

    /* BN bn_invstd: backward 需要. 给每层分配 [C] floats,
     * forward 训练/推理都写进去, backward 优先用它.
     * Phase1 已经算好 bn_invstd_total, 直接用. */
    if (bn_invstd_total > 0) {
        float *bn_invstd_pool = heap_caps_calloc(
            bn_invstd_total, sizeof(float), MALLOC_CAP_SPIRAM);
        if (!bn_invstd_pool) {
            ESP_LOGE(TAG, "bn_invstd_pool alloc failed");
            goto fail;
        }
        g_sww_runtime.bn_invstd_pool = bn_invstd_pool;
        /* 在 Phase 3 循环里逐层填指针 */
    }

    for (int i = 0; i < num_layers; i++) {
        sww_layer_t *l = &model->layers[i];

        /* saved_input: backward 时从这里读 forward 输入 */
        l->rt.input = g_sww_runtime.saved_inputs_pool + offsets[i].saved_off;

        /* dropout_mask: 训练时随机生成 0/1, backward 时 d_output × mask */
        l->rt.dropout_mask = g_sww_runtime.dropout_mask_pool + offsets[i].mask_off;

        /* BN bn_invstd: 指到 Phase 2.5 分配好的 pool */
        if (l->type == OP_BN && g_sww_runtime.bn_invstd_pool) {
            /* 按前面算的累计偏移: 再扫一遍填指针 (简单, 因为只有 4 层 BN) */
            size_t off = 0;
            for (int j = 0; j <= i; j++) {
                if (model->layers[j].type == OP_BN && j < i)
                    off += model->layers[j].p.bn.C;
            }
            l->rt.bn_invstd = g_sww_runtime.bn_invstd_pool + off;
        } else {
            l->rt.bn_invstd = NULL;
        }

        /* output 默认 ping_pong_A, forward_start 会重置首层, 后续每层 forward_end_layer 会切换 */
        l->rt.output = g_sww_runtime.ping_pong_A;
    }

    /* ---------- Phase 4: 回写 gradients/adam 指针到 model graph ---------- */
    model->gradients_psram = g_sww_runtime.gradients_pool;
    model->adam_m          = g_sww_runtime.adam_m;
    model->adam_v          = g_sww_runtime.adam_v;

    /* 清理临时数组 */
    heap_caps_free(offsets);

    /* 打印最终状态 */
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
 * Forward 开始
 * ============================================================ */

void sww_runtime_forward_start(const float *input_sample, int input_len)
{
    sww_runtime_t *rt = &g_sww_runtime;
    sww_model_graph_t *m = &g_sww_model;

    /* 样本 memcpy 到 DW0 saved_input 区域 (backward 要用) */
    memcpy(m->layers[0].rt.input, input_sample,
           (size_t)input_len * sizeof(float));

    /* DW0 output = ping_pong_B
     * (因为 DW0 是第一层, 我们让奇数层写 B, 偶数层写 A) */
    m->layers[0].rt.output = rt->ping_pong_B;

    rt->ping_pong_which = 1;  /* 当前最新 output 在 B (index 1) */
}

/* ============================================================
 * Forward **当前层 ops 执行完毕后**调用:
 *   1) 把 cur.output (pingpong) 存到 cur.input (saved pool) — backward 用
 *   2) 把 next.input 指到 cur.output — forward 链条直接用 pingpong, 不走 saved pool
 *   3) pingpong swap: next.output = 另一半
 *
 * ⚠️ 调用时机: **必须在 cur 层的 ops forward 之后, next 层的 ops forward 之前**
 * ============================================================ */

void sww_runtime_forward_end_layer(int layer_idx)
{
    sww_runtime_t *rt = &g_sww_runtime;
    sww_model_graph_t *m = &g_sww_model;

    if (layer_idx + 1 >= m->num_layers) return;  /* 最后一层不用再传 */

    sww_layer_t *cur  = &m->layers[layer_idx];
    sww_layer_t *next = &m->layers[layer_idx + 1];

    /* 切 pingpong: 下一层 output = 另一块 pingpong.
     * 注意: 不再覆盖 next->rt.input — 它永远是 saved pool 指针,
     *       backward 要从它读 forward 输入!
     *       forward 链条的 input 来源由 main loop 里显式决定 (fwd_input_src). */
    rt->ping_pong_which ^= 1;
    next->rt.output = (rt->ping_pong_which == 0)
        ? rt->ping_pong_A : rt->ping_pong_B;
}

/* ============================================================
 * Forward 完成: 取 Softmax 层 output 指针
 * ============================================================ */

const float* sww_runtime_forward_get_output(void)
{
    sww_model_graph_t *m = &g_sww_model;
    return m->layers[m->num_layers - 1].rt.output;
}

/* ============================================================
 * Backward 开始
 * ============================================================ */

void sww_runtime_backward_start(float *dlogits /* [NUM_CLASSES] */)
{
    sww_runtime_t *rt = &g_sww_runtime;

    /* 🔥 关键: 两块 pingpong 必须清零 — DW backward dInput 用 += 跨时间步累加,
     * 不清零会把 forward 残留的脏值加进梯度, 从 DW3 一路污染到 DW0 */
    size_t pp_bytes = (size_t)rt->ping_pong_size * sizeof(float);
    memset(rt->ping_pong_A, 0, pp_bytes);
    memset(rt->ping_pong_B, 0, pp_bytes);

    /* dlogits = dLoss/dLogits, 由 softmax+CE 合并算子产出.
     * 我们把它写到 "forward 最后一层 output 所在的那块 pingpong".
     * backward 遍历从末层开始, 每层算子:
     *   d_output = 某块 pingpong 上的梯度 (从下一层算子拿到)
     *   input    = saved_inputs_pool 里该层 forward 的输入
     *   d_input  = 另一块 pingpong (写回)
     *   dW, db   = 写到 gradients_pool 对应位置 */

    float *target = (rt->ping_pong_which == 0)
        ? rt->ping_pong_A : rt->ping_pong_B;
    memcpy(target, dlogits, NUM_CLASSES * sizeof(float));

    /* backward 逐层处理完后, d_input 会写到另一块.
     * ping_pong_which 在 backward_end_layer 里会 toggle. */
}

/* backward 每层结束: pingpong 切换 */
void sww_runtime_backward_end_layer(int layer_idx)
{
    (void)layer_idx;
    sww_runtime_t *rt = &g_sww_runtime;
    rt->ping_pong_which ^= 1;
}

/* ============================================================
 * 释放
 * 安全处理部分初始化状态, 多次调用无影响
 * ============================================================ */

void sww_runtime_deinit(void)
{
    runtime_release_all();
    memset(&g_sww_runtime, 0, sizeof(g_sww_runtime));
    ESP_LOGI(TAG, "runtime deinit done");
}

/* ============================================================
 * Dump — 内存统计 + 调试信息
 * ============================================================ */

void sww_runtime_dump_info(void)
{
    sww_runtime_t *rt = &g_sww_runtime;
    sww_model_graph_t *m = &g_sww_model;

    /* 内部 SRAM 当前状态 */
    multi_heap_info_t sram_info;
    heap_caps_get_info(&sram_info, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

    /* PSRAM 当前状态 */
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
    ESP_LOGI(TAG, "  [dropout_mask]   %-12lu bytes   ptr=%p",
             (unsigned long)rt->total_mask_bytes, rt->dropout_mask_pool);
    ESP_LOGI(TAG, "  [gradients]      %-12lu bytes   ptr=%p",
             (unsigned long)rt->total_gradients_bytes, rt->gradients_pool);
    ESP_LOGI(TAG, "  [adam_m]         %-12lu bytes   ptr=%p",
             (unsigned long)rt->total_gradients_bytes, rt->adam_m);
    ESP_LOGI(TAG, "  [adam_v]         %-12lu bytes   ptr=%p",
             (unsigned long)rt->total_gradients_bytes, rt->adam_v);
    ESP_LOGI(TAG, "  PSRAM used       %-12lu bytes  (free=%lu, max_contig=%lu)",
             (unsigned long)psram_info.total_allocated_bytes,
             (unsigned long)psram_info.total_free_bytes,
             (unsigned long)psram_info.largest_free_block);
    ESP_LOGI(TAG, "====================================================");
    ESP_LOGI(TAG, "  runtime total    %-12lu bytes  (不含 weights)",
             (unsigned long)rt->total_runtime_bytes);
    ESP_LOGI(TAG, "  weights          %-12lu bytes",
             (unsigned long)m->weights_total_bytes);
    ESP_LOGI(TAG, "  GRAND TOTAL      %-12lu bytes  (%.1f KB)",
             (unsigned long)(rt->total_runtime_bytes + m->weights_total_bytes),
             (rt->total_runtime_bytes + m->weights_total_bytes) / 1024.0f);
    ESP_LOGI(TAG, "====================================================");
}
