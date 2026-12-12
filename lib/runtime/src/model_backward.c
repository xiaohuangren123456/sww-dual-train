#include "model_backward.h"

static const char *TAG = "model_bwd";

static model_backward_profile_t g_profile;

/* ============================================================
 * Profiling
 * ============================================================ */

const model_backward_profile_t *
model_backward_get_profile(void)
{
    return &g_profile;
}

/* ============================================================
 * Gradient initialization
 *
 * Normal mode:
 *     Each layer owns persistent gradients in PSRAM.
 *
 * SRAM mode:
 *     Gradients are stored in the reusable SRAM buffers.
 *     Since the SRAM experiment does not perform parameter
 *     updates, gradients do not need to be copied back
 *     to PSRAM.
 * ============================================================ */

static void model_zero_grad(buffer_t *buf)
{
    int num_layers =
        g_model_graph.num_layers;

    for (int i = 0;
         i < num_layers;
         i++)
    {
        layer_t *l =
            &g_model_graph.layers[i];

        if (!l->rt.grad.w_grad ||
            !l->rt.grad.b_grad)
        {
            continue;
        }

        if (l->type == OP_FC)
        {
            memset(
                l->rt.grad.w_grad,
                0,
                sizeof(float) *
                    l->param.fc.in_ch *
                    l->param.fc.out_ch);

            memset(
                l->rt.grad.b_grad,
                0,
                sizeof(float) *
                    l->param.fc.out_ch);
        }

        else if (l->type == OP_CONV ||
                 l->type == OP_PW)
        {
            memset(
                l->rt.grad.w_grad,
                0,
                sizeof(float) *
                    l->param.conv.in_ch *
                    l->param.conv.out_ch *
                    l->param.conv.kernel);

            memset(
                l->rt.grad.b_grad,
                0,
                sizeof(float) *
                    l->param.conv.out_ch);
        }

        else if (l->type == OP_DW)
        {
            memset(
                l->rt.grad.w_grad,
                0,
                sizeof(float) *
                    l->param.dw.channels *
                    l->param.dw.kernel);

            memset(
                l->rt.grad.b_grad,
                0,
                sizeof(float) *
                    l->param.dw.channels);
        }
    }
}

static void model_apply_grad(void)
{
    int num_layers = g_model_graph.num_layers;

    for (int i = 0; i < num_layers; i++)
    {
        layer_t *l = &g_model_graph.layers[i];

        if (l->type == OP_FC)
        {
            int in = l->param.fc.in_ch;
            int out = l->param.fc.out_ch;

            for (int j = 0; j < in * out; j++)
            {
                l->param.fc.weight[j] -=
                    LEARNING_RATE * l->rt.grad.w_grad[j];
            }

            for (int j = 0; j < out; j++)
            {
                l->param.fc.bias[j] -=
                    LEARNING_RATE * l->rt.grad.b_grad[j];
            }
        }

        else if (l->type == OP_CONV ||
                 l->type == OP_PW)
        {
            int in = l->param.conv.in_ch;
            int out = l->param.conv.out_ch;

            for (int j = 0; j < in * out; j++)
            {
                l->param.conv.weight[j] -=
                    LEARNING_RATE * l->rt.grad.w_grad[j];
            }

            for (int j = 0; j < out; j++)
            {
                l->param.conv.bias[j] -=
                    LEARNING_RATE * l->rt.grad.b_grad[j];
            }
        }

        else if (l->type == OP_DW)
        {
            int ch = l->param.dw.channels;
            int k = l->param.dw.kernel;

            for (int j = 0; j < ch * k; j++)
            {
                l->param.dw.weight[j] -=
                    LEARNING_RATE * l->rt.grad.w_grad[j];
            }

            for (int j = 0; j < ch; j++)
            {
                l->param.dw.bias[j] -=
                    LEARNING_RATE * l->rt.grad.b_grad[j];
            }
        }
    }
}

#if ENABLE_SRAM_PARAM
static void sram_zero_gradient(buffer_t *buf)
{
    if (!buf)
    {
        return;
    }

    memset(
        buf->grad_weight,
        0,
        buf->max_weight_size);

    memset(
        buf->grad_bias,
        0,
        buf->max_bias_size);
}
#endif

/* ============================================================
 * Load activation required by backward propagation
 *
 * Normal mode:
 *     Directly use the layer input stored in PSRAM.
 *
 * SRAM mode:
 *     Copy the current layer input from PSRAM into the
 *     reusable SRAM residual buffer.
 *
 * Note:
 *     This buffer is reused because only the input of the
 *     current backward layer is required during execution.
 * ============================================================ */

static float *
get_backward_input(
    buffer_t *buf,
    layer_t *layer)
{
#if ENABLE_SRAM_PARAM

    if (layer->rt.input &&
        layer->in_size > 0)
    {
        memcpy(
            buf->residual,
            layer->rt.input,
            sizeof(float) *
                layer->in_size);

        return buf->residual;
    }

    return NULL;

#else

    (void)buf;

    return layer->rt.input;

#endif
}

/* ============================================================
 * Backward execution
 * ============================================================ */

void model_backward_run(
    buffer_t *buf,
    const float *output,
    int label)
{
#if ENABLE_PROFILE

    memset(
        &g_profile,
        0,
        sizeof(g_profile));

#endif

    /*
     * In PSRAM mode this clears the persistent layer
     * gradients.
     *
     * In SRAM mode gradients are cleared when each
     * parameterized layer is processed.
     */
#if !ENABLE_SRAM_PARAM

    model_zero_grad(buf);

#endif

    float *grad_in =
        buf->buf_a;

    float *grad_out =
        buf->buf_b;

    float *tmp;

    int num_layers =
        g_model_graph.num_layers;

    /* ========================================================
     * Reverse layer execution
     * ======================================================== */

    for (int i = num_layers - 1;
         i >= 0;
         i--)
    {
        layer_t *l =
            &g_model_graph.layers[i];

        /* ----------------------------------------------------
         * Residual addition
         * ---------------------------------------------------- */

        if (l->type == OP_ADD)
        {
            memcpy(
                buf->residual,
                grad_in,
                sizeof(float) *
                    l->in_size);

            continue;
        }

        /* ----------------------------------------------------
         * Select layer parameters
         *
         * The buffer interface hides the difference between
         * PSRAM and SRAM parameter storage.
         * ---------------------------------------------------- */

        float *weight = NULL;
        float *bias = NULL;

        if (buffer_load_layer_params(
                buf,
                l,
                &weight,
                &bias) != 0)
        {
            /*
             * Operators without parameters do not require
             * weight or bias.
             */
            if (l->type == OP_CONV ||
                l->type == OP_PW ||
                l->type == OP_DW ||
                l->type == OP_FC)
            {
                ESP_LOGE(
                    TAG,
                    "Failed to load parameters for layer %s",
                    l->name);

                return;
            }
        }

        /* ----------------------------------------------------
         * Load activation required by backward propagation
         * ---------------------------------------------------- */

        float *layer_input = NULL;

        switch (l->type)
        {
        case OP_CONV:
        case OP_DW:
        case OP_PW:
        case OP_RELU6:
        case OP_FC:

            layer_input =
                get_backward_input(
                    buf,
                    l);

            break;

        default:

            layer_input = NULL;

            break;
        }

        /* ----------------------------------------------------
         * Clear output gradient
         *
         * grad_out is the ping-pong buffer used to store
         * the gradient of the current layer input.
         * ---------------------------------------------------- */

        memset(
            grad_out,
            0,
            sizeof(float) *
                l->in_size);

        /* ----------------------------------------------------
         * Select parameter gradients
         *
         * Normal mode:
         *     persistent gradients in PSRAM.
         *
         * SRAM mode:
         *     reusable SRAM gradient buffers.
         *     No copy-back is performed.
         * ---------------------------------------------------- */

        float *w_grad = NULL;
        float *b_grad = NULL;

        bool parameterized =
            (l->type == OP_CONV ||
             l->type == OP_PW ||
             l->type == OP_DW ||
             l->type == OP_FC);

        if (parameterized)
        {
            if (buffer_get_layer_gradients(
                    buf,
                    l,
                    &w_grad,
                    &b_grad) != 0)
            {
                ESP_LOGE(
                    TAG,
                    "Failed to get gradients for layer %s",
                    l->name);

                return;
            }

#if ENABLE_SRAM_PARAM

            /*
             * The reusable SRAM gradient buffers are used
             * exclusively by the current layer.
             */
            sram_zero_gradient(buf);

#endif
        }

        /* ----------------------------------------------------
         * Initialize layer profile
         * ---------------------------------------------------- */

#if ENABLE_PROFILE

        layer_backward_profile_t *lp =
            &g_profile.layers[g_profile.num_layers];

        memset(
            lp,
            0,
            sizeof(*lp));

        strncpy(
            lp->name,
            l->name,
            MAX_PROFILE_NAME_LEN - 1);

        lp->name[MAX_PROFILE_NAME_LEN - 1] =
            '\0';

#endif

        /* ====================================================
         * Operator execution
         * ==================================================== */

        switch (l->type)
        {
            /* =================================================
             * Standard convolution
             * ================================================= */

        case OP_CONV:
        {
#if ENABLE_PROFILE

            uint64_t t0 =
                esp_timer_get_time();

#endif

            conv1d_backward(
                layer_input,
                grad_in,
                weight,
                w_grad,
                b_grad,
                grad_out,
                l->in_len,
                l->param.conv.in_ch,
                l->param.conv.out_ch,
                l->param.conv.kernel,
                l->param.conv.stride);

#if ENABLE_PROFILE

            lp->total_us =
                esp_timer_get_time() -
                t0;

#endif

            break;
        }

            /* =================================================
             * Global average pooling
             * ================================================= */

        case OP_GAP:
        {
#if ENABLE_PROFILE

            uint64_t t0 =
                esp_timer_get_time();

#endif

            global_avg_pool1d_backward(
                grad_in,
                grad_out,
                l->in_len,
                l->param.gap.channels);

#if ENABLE_PROFILE

            lp->total_us =
                esp_timer_get_time() -
                t0;

#endif

            break;
        }

            /* =================================================
             * ReLU6
             * ================================================= */

        case OP_RELU6:
        {
#if ENABLE_PROFILE

            uint64_t t0 =
                esp_timer_get_time();

#endif

            relu6_backward(
                layer_input,
                grad_in,
                grad_out,
                l->out_size);

#if ENABLE_PROFILE

            lp->total_us =
                esp_timer_get_time() -
                t0;

#endif

            break;
        }

            /* =================================================
             * Fully connected
             * ================================================= */

        case OP_FC:
        {
            /*
             * The final FC layer receives the gradient from
             * the softmax output.
             */
            if (i == num_layers - 1)
            {
                softmax_backward(
                    output,
                    label,
                    grad_in,
                    l->param.fc.out_ch);
            }

#if ENABLE_PROFILE

            uint64_t t0 =
                esp_timer_get_time();

#endif

            dense_backward(
                layer_input,
                grad_in,
                grad_out,
                weight,
                w_grad,
                b_grad,
                l->param.fc.in_ch,
                l->param.fc.out_ch);

#if ENABLE_PROFILE

            lp->total_us =
                esp_timer_get_time() -
                t0;

#endif

            break;
        }

            /* =================================================
             * Pointwise convolution
             * ================================================= */

        case OP_PW:
        {
            backward_profile_t p;

#if ENABLE_MULTICORE

            p =
                pw_conv1d_backward_multicore(
                    layer_input,
                    grad_in,
                    weight,
                    w_grad,
                    b_grad,
                    grad_out,
                    l->in_len,
                    l->param.conv.in_ch,
                    l->param.conv.out_ch);

#else

            p =
                pw_conv1d_backward(
                    layer_input,
                    grad_in,
                    weight,
                    w_grad,
                    b_grad,
                    grad_out,
                    l->in_len,
                    l->param.conv.in_ch,
                    l->param.conv.out_ch);

#endif

#if ENABLE_PROFILE

            lp->weight_us =
                p.weight_us;

            lp->input_us =
                p.input_us;

            lp->total_us =
                p.total_us;

            lp->core0_input_us =
                p.core0_input_us;

            lp->core0_weight_us =
                p.core0_weight_us;

            lp->core1_input_us =
                p.core1_input_us;

            lp->core1_weight_us =
                p.core1_weight_us;

            lp->weight_sync_us =
                p.weight_sync_us;

            lp->input_sync_us =
                p.input_sync_us;

#endif

            /*
             * Add the residual gradient when required.
             */
            if (l->rt.save_residual)
            {
#if ENABLE_PROFILE

                uint64_t t0 =
                    esp_timer_get_time();

#endif

                for (int j = 0;
                     j < l->in_size;
                     j++)
                {
                    grad_out[j] +=
                        buf->residual[j];
                }

#if ENABLE_PROFILE

                g_profile.total_us +=
                    esp_timer_get_time() -
                    t0;

#endif
            }

            break;
        }

            /* =================================================
             * Depthwise convolution
             * ================================================= */

        case OP_DW:
        {
            backward_profile_t p;

#if ENABLE_MULTICORE

            p =
                dw_conv1d_backward_multicore(
                    layer_input,
                    grad_in,
                    weight,
                    w_grad,
                    b_grad,
                    grad_out,
                    l->in_len,
                    l->param.dw.channels,
                    l->param.dw.kernel,
                    l->param.dw.stride);

#else

            p =
                dw_conv1d_backward(
                    layer_input,
                    grad_in,
                    weight,
                    w_grad,
                    b_grad,
                    grad_out,
                    l->in_len,
                    l->param.dw.channels,
                    l->param.dw.kernel,
                    l->param.dw.stride);

#endif

#if ENABLE_PROFILE

            lp->weight_us =
                p.weight_us;

            lp->input_us =
                p.input_us;

            lp->total_us =
                p.total_us;

            lp->core0_input_us =
                p.core0_input_us;

            lp->core0_weight_us =
                p.core0_weight_us;

            lp->core1_input_us =
                p.input_us;

            lp->core1_weight_us =
                p.core1_weight_us;

            lp->weight_sync_us =
                p.weight_sync_us;

            lp->input_sync_us =
                p.input_sync_us;

#endif

            break;
        }

            /* =================================================
             * Unknown / unsupported operator
             * ================================================= */

        default:

            continue;
        }

        /* ----------------------------------------------------
         * No gradient copy-back in SRAM mode
         *
         * In SRAM mode, the current layer gradient remains in
         * the reusable SRAM gradient buffer. The buffer is
         * reused by the next parameterized layer.
         *
         * Therefore, gradients are not persistent and are not
         * used for parameter updates in this experiment.
         * ---------------------------------------------------- */

#if ENABLE_PROFILE

        g_profile.total_us +=
            lp->total_us;

        g_profile.num_layers++;

#endif

        /* ----------------------------------------------------
         * Ping-pong gradient buffers
         * ---------------------------------------------------- */

        tmp =
            grad_in;

        grad_in =
            grad_out;

        grad_out =
            tmp;
    }

#if !ENABLE_SRAM_PARAM

    /*
     * In normal mode, all layer gradients are stored
     * persistently in PSRAM and can therefore be used
     * to update the model parameters.
     */
    model_apply_grad();

#else

    /*
     * In SRAM mode, gradients are stored only in the
     * reusable SRAM buffers and are intentionally not
     * copied back to persistent storage.
     *
     * Therefore, parameter updates are disabled and
     * this configuration does not support a complete
     * parameter-update training loop.
     */

#endif
}