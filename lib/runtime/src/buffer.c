#include "buffer.h"

static const char *TAG = "BUFFER";

mempool_t g_psram_pool;

static uint8_t *g_psram_mem = NULL;

/* ============================================================
 * Memory alignment
 * ============================================================ */

static inline size_t align32(size_t size)
{
    return (size + 31) & ~31;
}

/* ============================================================
 * Internal SRAM allocation
 * ============================================================ */

static void *sram_alloc(size_t size)
{
    return heap_caps_malloc(
        align32(size),
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
}

static void sram_free(void *ptr)
{
    if (ptr)
    {
        heap_caps_free(ptr);
    }
}

/* ============================================================
 * PSRAM memory pool
 * ============================================================ */

static void pool_init(
    mempool_t *pool,
    void *buffer,
    size_t size)
{
    pool->base = (uint8_t *)buffer;
    pool->size = size;
    pool->offset = 0;

    ESP_LOGI(
        TAG,
        "PSRAM pool init: %p size=%d",
        buffer,
        (int)size);
}

void *pool_alloc(
    mempool_t *pool,
    size_t size,
    const char *tag)
{
    size_t aligned_size = align32(size);

    if (pool->offset + aligned_size > pool->size)
    {
        ESP_LOGE(
            TAG,
            "[%s] pool OOM need=%d remain=%d",
            tag,
            (int)aligned_size,
            (int)(pool->size - pool->offset));

        return NULL;
    }

    void *ptr = pool->base + pool->offset;

    pool->offset += aligned_size;

    return ptr;
}

/* ============================================================
 * Layer input requirement
 * ============================================================ */

static bool layer_need_input(layer_t *layer)
{
    switch (layer->type)
    {
    case OP_CONV:
    case OP_PW:
    case OP_DW:
    case OP_FC:
    case OP_RELU6:
        return true;

    default:
        return false;
    }
}

/* ============================================================
 * PSRAM memory requirement
 *
 * PSRAM stores layer input tensors and their corresponding
 * parameter gradients. Model parameters are managed by the
 * model storage module and are not included in this pool.
 * ============================================================ */

static size_t calc_psram_size(void)
{
    model_graph_t *graph = &g_model_graph;

    size_t total_size = 0;

    for (int i = 0; i < graph->num_layers; i++)
    {
        layer_t *layer = &graph->layers[i];

        /* ----------------------------------------------------
         * Layer input tensor
         * ---------------------------------------------------- */

        if (layer_need_input(layer))
        {
            total_size += align32(
                sizeof(float) * layer->in_size);
        }

        /* ----------------------------------------------------
         * Parameter gradients
         * ---------------------------------------------------- */

        switch (layer->type)
        {
        case OP_CONV:
        case OP_PW:
        {
            int in_ch = layer->param.conv.in_ch;
            int out_ch = layer->param.conv.out_ch;
            int kernel = layer->param.conv.kernel;

            size_t weight_grad_size =
                sizeof(float) *
                (size_t)in_ch *
                out_ch *
                kernel;

            size_t bias_grad_size =
                sizeof(float) *
                out_ch;

            total_size += align32(weight_grad_size);
            total_size += align32(bias_grad_size);

            break;
        }

        case OP_DW:
        {
            int channels = layer->param.dw.channels;
            int kernel = layer->param.dw.kernel;

            size_t weight_grad_size =
                sizeof(float) *
                (size_t)channels *
                kernel;

            size_t bias_grad_size =
                sizeof(float) *
                channels;

            total_size += align32(weight_grad_size);
            total_size += align32(bias_grad_size);

            break;
        }

        case OP_FC:
        {
            int in_ch = layer->param.fc.in_ch;
            int out_ch = layer->param.fc.out_ch;

            size_t weight_grad_size =
                sizeof(float) *
                (size_t)in_ch *
                out_ch;

            size_t bias_grad_size =
                sizeof(float) *
                out_ch;

            total_size += align32(weight_grad_size);
            total_size += align32(bias_grad_size);

            break;
        }

        default:
            break;
        }
    }

    return total_size;
}

/* ============================================================
 * Maximum SRAM buffer sizes
 *
 * Parameter and gradient tensors of the same layer have
 * identical shapes. The four SRAM buffers therefore use
 * reusable storage sized according to the largest weight
 * and bias tensors in the model.
 * ============================================================ */

#if ENABLE_SRAM_PARAM

static void calc_sram_buffer_size(
    size_t *max_weight_size,
    size_t *max_bias_size)
{
    model_graph_t *graph = &g_model_graph;

    size_t max_weight_count = 0;
    size_t max_bias_count = 0;

    for (int i = 0; i < graph->num_layers; i++)
    {
        layer_t *layer = &graph->layers[i];

        size_t weight_count = 0;
        size_t bias_count = 0;

        switch (layer->type)
        {
        case OP_CONV:
        case OP_PW:
        {
            int in_ch = layer->param.conv.in_ch;
            int out_ch = layer->param.conv.out_ch;
            int kernel = layer->param.conv.kernel;

            weight_count =
                (size_t)in_ch *
                out_ch *
                kernel;

            bias_count =
                (size_t)out_ch;

            break;
        }

        case OP_DW:
        {
            int channels = layer->param.dw.channels;
            int kernel = layer->param.dw.kernel;

            weight_count =
                (size_t)channels *
                kernel;

            bias_count =
                (size_t)channels;

            break;
        }

        case OP_FC:
        {
            int in_ch = layer->param.fc.in_ch;
            int out_ch = layer->param.fc.out_ch;

            weight_count =
                (size_t)in_ch *
                out_ch;

            bias_count =
                (size_t)out_ch;

            break;
        }

        default:
            break;
        }

        if (weight_count > max_weight_count)
        {
            max_weight_count = weight_count;
        }

        if (bias_count > max_bias_count)
        {
            max_bias_count = bias_count;
        }
    }

    *max_weight_size =
        align32(sizeof(float) * max_weight_count);

    *max_bias_size =
        align32(sizeof(float) * max_bias_count);
}

#endif

/* ============================================================
 * Buffer initialization
 * ============================================================ */

int buffer_init(buffer_t *buf)
{
    memset(buf, 0, sizeof(buffer_t));

    model_graph_t *graph = &g_model_graph;

    int max_tensor = 0;

    /* --------------------------------------------------------
     * Determine the largest intermediate tensor.
     * -------------------------------------------------------- */

    for (int i = 0; i < graph->num_layers; i++)
    {
        if (graph->layers[i].out_size > max_tensor)
        {
            max_tensor = graph->layers[i].out_size;
        }

        if (graph->layers[i].in_size > max_tensor)
        {
            max_tensor = graph->layers[i].in_size;
        }
    }

    ESP_LOGI(
        TAG,
        "max tensor = %d",
        max_tensor);

    size_t tensor_size =
        sizeof(float) * max_tensor;

    /* --------------------------------------------------------
     * Intermediate tensor buffers
     * -------------------------------------------------------- */

    buf->buf_a =
        sram_alloc(tensor_size);

    buf->buf_b =
        sram_alloc(tensor_size);

    buf->residual =
        sram_alloc(tensor_size);

    if (!buf->buf_a ||
        !buf->buf_b ||
        !buf->residual)
    {
        ESP_LOGE(
            TAG,
            "SRAM tensor allocation failed");

        return -1;
    }

#if ENABLE_SRAM_PARAM

    /* --------------------------------------------------------
     * Reusable parameter and gradient buffers
     * -------------------------------------------------------- */

    calc_sram_buffer_size(
        &buf->max_weight_size,
        &buf->max_bias_size);

    ESP_LOGI(
        TAG,
        "SRAM max weight = %d bytes",
        (int)buf->max_weight_size);

    ESP_LOGI(
        TAG,
        "SRAM max bias   = %d bytes",
        (int)buf->max_bias_size);

    /*
     * Weight parameter buffer.
     */
    buf->param_weight =
        sram_alloc(buf->max_weight_size);

    /*
     * Bias parameter buffer.
     */
    buf->param_bias =
        sram_alloc(buf->max_bias_size);

    /*
     * Weight gradient buffer.
     *
     * Parameter and gradient tensors have the same shape,
     * so the gradient buffer uses the same capacity.
     */
    buf->grad_weight =
        sram_alloc(buf->max_weight_size);

    /*
     * Bias gradient buffer.
     */
    buf->grad_bias =
        sram_alloc(buf->max_bias_size);

    if (!buf->param_weight ||
        !buf->param_bias ||
        !buf->grad_weight ||
        !buf->grad_bias)
    {
        ESP_LOGE(
            TAG,
            "SRAM parameter/gradient allocation failed");

        return -1;
    }

#endif

    /* ========================================================
     * PSRAM pool
     * ======================================================== */

    size_t psram_size =
        calc_psram_size();

    ESP_LOGI(
        TAG,
        "PSRAM required = %d bytes",
        (int)psram_size);

    g_psram_mem =
        psram_malloc(psram_size);

    if (!g_psram_mem)
    {
        ESP_LOGE(
            TAG,
            "PSRAM allocation failed");

        return -1;
    }

    pool_init(
        &g_psram_pool,
        g_psram_mem,
        psram_size);

    /* ========================================================
     * Allocate layer runtime data in PSRAM
     * ======================================================== */

    for (int i = 0; i < graph->num_layers; i++)
    {
        layer_t *layer =
            &graph->layers[i];

        /* ----------------------------------------------------
         * Layer input tensor
         * ---------------------------------------------------- */

        if (layer_need_input(layer))
        {
            layer->rt.input =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        layer->in_size,
                    layer->name);

            if (!layer->rt.input)
            {
                return -1;
            }
        }

        /* ----------------------------------------------------
         * Parameter gradients
         * ---------------------------------------------------- */

        switch (layer->type)
        {
        case OP_CONV:
        case OP_PW:
        {
            int in_ch =
                layer->param.conv.in_ch;

            int out_ch =
                layer->param.conv.out_ch;

            int kernel =
                layer->param.conv.kernel;

            layer->rt.grad.w_grad =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        (size_t)in_ch *
                        out_ch *
                        kernel,
                    "weight_grad");

            layer->rt.grad.b_grad =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        out_ch,
                    "bias_grad");

            break;
        }

        case OP_DW:
        {
            int channels =
                layer->param.dw.channels;

            int kernel =
                layer->param.dw.kernel;

            layer->rt.grad.w_grad =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        (size_t)channels *
                        kernel,
                    "weight_grad");

            layer->rt.grad.b_grad =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        channels,
                    "bias_grad");

            break;
        }

        case OP_FC:
        {
            int in_ch =
                layer->param.fc.in_ch;

            int out_ch =
                layer->param.fc.out_ch;

            layer->rt.grad.w_grad =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        (size_t)in_ch *
                        out_ch,
                    "weight_grad");

            layer->rt.grad.b_grad =
                (float *)pool_alloc(
                    &g_psram_pool,
                    sizeof(float) *
                        out_ch,
                    "bias_grad");

            break;
        }

        default:
            break;
        }
    }

    ESP_LOGI(
        TAG,
        "buffer init done");

    return 0;
}

/* ============================================================
 * Generic PSRAM-to-SRAM transfer
 * ============================================================ */

#if ENABLE_SRAM_PARAM

static int buffer_copy_psram_to_sram(
    float *dst,
    size_t dst_capacity,
    const float *src,
    size_t count)
{
    if (!dst || !src)
    {
        return -1;
    }

    size_t bytes =
        count * sizeof(float);

    if (bytes > dst_capacity)
    {
        ESP_LOGE(
            TAG,
            "SRAM buffer too small: need=%d capacity=%d",
            (int)bytes,
            (int)dst_capacity);

        return -1;
    }

    memcpy(
        dst,
        src,
        bytes);

    return 0;
}
#endif

int buffer_load_layer_params(
    buffer_t *buf,
    layer_t *layer,
    float **weight,
    float **bias)
{
#if ENABLE_SRAM_PARAM

    size_t weight_count = 0;
    size_t bias_count = 0;

    const float *weight_src = NULL;
    const float *bias_src = NULL;

    switch (layer->type)
    {
    case OP_CONV:
    case OP_PW:
    {
        int in_ch = layer->param.conv.in_ch;
        int out_ch = layer->param.conv.out_ch;
        int kernel = layer->param.conv.kernel;

        weight_count =
            (size_t)in_ch *
            out_ch *
            kernel;

        bias_count =
            (size_t)out_ch;

        weight_src =
            layer->param.conv.weight;

        bias_src =
            layer->param.conv.bias;

        break;
    }

    case OP_DW:
    {
        int channels = layer->param.dw.channels;
        int kernel = layer->param.dw.kernel;

        weight_count =
            (size_t)channels *
            kernel;

        bias_count =
            (size_t)channels;

        weight_src =
            layer->param.dw.weight;

        bias_src =
            layer->param.dw.bias;

        break;
    }

    case OP_FC:
    {
        int in_ch = layer->param.fc.in_ch;
        int out_ch = layer->param.fc.out_ch;

        weight_count =
            (size_t)in_ch *
            out_ch;

        bias_count =
            (size_t)out_ch;

        weight_src =
            layer->param.fc.weight;

        bias_src =
            layer->param.fc.bias;

        break;
    }

    default:
        *weight = NULL;
        *bias = NULL;
        return -1;
    }

    if (buffer_copy_psram_to_sram(
            buf->param_weight,
            buf->max_weight_size,
            weight_src,
            weight_count) != 0)
    {
        return -1;
    }

    if (buffer_copy_psram_to_sram(
            buf->param_bias,
            buf->max_bias_size,
            bias_src,
            bias_count) != 0)
    {
        return -1;
    }

    *weight = buf->param_weight;
    *bias = buf->param_bias;

    return 0;

#else

    /*
     * Normal mode:
     * directly use the model parameters.
     */
    switch (layer->type)
    {
    case OP_CONV:
    case OP_PW:
        *weight = layer->param.conv.weight;
        *bias = layer->param.conv.bias;
        break;

    case OP_DW:
        *weight = layer->param.dw.weight;
        *bias = layer->param.dw.bias;
        break;

    case OP_FC:
        *weight = layer->param.fc.weight;
        *bias = layer->param.fc.bias;
        break;

    default:
        *weight = NULL;
        *bias = NULL;
        return -1;
    }

    return 0;

#endif
}

int buffer_get_layer_gradients(
    buffer_t * buf,
    layer_t * layer,
    float **w_grad,
    float **b_grad)
{
#if ENABLE_SRAM_PARAM

        /*
         * SRAM mode:
         * all parameterized layers share the same reusable
         * gradient buffers.
         *
         * The buffers are cleared before each layer is processed.
         */
        switch (layer->type)
        {
        case OP_CONV:
        case OP_PW:
        case OP_DW:
        case OP_FC:

            *w_grad =
                buf->grad_weight;

            *b_grad =
                buf->grad_bias;

            return 0;

        default:

            *w_grad = NULL;
            *b_grad = NULL;

            return -1;
        }

#else

    /*
     * Normal mode:
     * each layer owns persistent gradient buffers in PSRAM.
     */
    switch (layer->type)
    {
    case OP_CONV:
    case OP_PW:
    case OP_DW:
    case OP_FC:

        *w_grad =
            layer->rt.grad.w_grad;

        *b_grad =
            layer->rt.grad.b_grad;

        return 0;

    default:

        *w_grad = NULL;
        *b_grad = NULL;

        return -1;
    }

#endif
}

/* ============================================================
    * Buffer release
    * ============================================================ */

void buffer_free(buffer_t * buf)
{
    if (!buf)
    {
        return;
    }

    /* Intermediate tensor buffers. */
    sram_free(buf->buf_a);
    sram_free(buf->buf_b);
    sram_free(buf->residual);

    buf->buf_a = NULL;
    buf->buf_b = NULL;
    buf->residual = NULL;

#if ENABLE_SRAM_PARAM

    /* Reusable parameter buffers. */
    sram_free(buf->param_weight);
    sram_free(buf->param_bias);

    buf->param_weight = NULL;
    buf->param_bias = NULL;

    /* Reusable gradient buffers. */
    sram_free(buf->grad_weight);
    sram_free(buf->grad_bias);

    buf->grad_weight = NULL;
    buf->grad_bias = NULL;

    buf->max_weight_size = 0;
    buf->max_bias_size = 0;

#endif

    /* PSRAM runtime storage. */
    if (g_psram_mem)
    {
        psram_free(g_psram_mem);
        g_psram_mem = NULL;
    }

    memset(
        &g_psram_pool,
        0,
        sizeof(g_psram_pool));

    ESP_LOGI(
        TAG,
        "buffer freed");
}
