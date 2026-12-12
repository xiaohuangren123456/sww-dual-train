#include "model_forward.h"

static const char *TAG = "model_forward";

static model_forward_profile_t s_profile;

/* ============================================================
 * Profiling
 * ============================================================ */

const model_forward_profile_t *model_forward_get_profile(void)
{
    return &s_profile;
}

/* ============================================================
 * Forward execution
 * ============================================================ */

void model_forward_run(
    const float *input,
    buffer_t *buf,
    float *output)
{
#if ENABLE_PROFILE

    memset(
        &s_profile,
        0,
        sizeof(s_profile));

#endif

    float *in_ptr = buf->buf_a;
    float *out_ptr = buf->buf_b;

    layer_t *first =
        &g_model_graph.layers[0];

    int input_size =
        first->in_len *
        first->param.conv.in_ch;

    /*
     * Copy input data into the runtime activation buffer.
     */
    memcpy(
        in_ptr,
        input,
        sizeof(float) * input_size);

    /* ========================================================
     * Layer execution
     * ======================================================== */

    for (int i = 0;
         i < g_model_graph.num_layers;
         i++)
    {
        layer_t *layer =
            &g_model_graph.layers[i];

#if ENABLE_PROFILE

        layer_forward_profile_t *profile =
            &s_profile.layers[s_profile.num_layers];

        memset(
            profile,
            0,
            sizeof(layer_forward_profile_t));

        strncpy(
            profile->name,
            layer->name,
            MAX_PROFILE_NAME_LEN - 1);

        profile->name[MAX_PROFILE_NAME_LEN - 1] =
            '\0';

#endif

        float *cur_out =
            out_ptr;

        /* ====================================================
         * Save tensors required by training
         * ==================================================== */

        int save_size;

        if (i == 0)
        {
            save_size = input_size;
        }
        else
        {
            save_size =
                g_model_graph.layers[i - 1].out_size;
        }

        /*
         * Save layer input when required by training.
         */
        if (layer->rt.input)
        {
            memcpy(
                layer->rt.input,
                in_ptr,
                sizeof(float) * save_size);
        }

        /*
         * Save residual input when required.
         */
        if (layer->rt.save_residual)
        {
            memcpy(
                buf->residual,
                in_ptr,
                sizeof(float) * save_size);
        }

        /* ====================================================
         * Select parameter location
         *
         * Normal mode:
         *     weight/bias point directly to model parameters
         *     stored in PSRAM.
         *
         * SRAM mode:
         *     parameters are copied into the reusable SRAM
         *     buffers allocated during buffer_init().
         * ==================================================== */

        float *weight = NULL;
        float *bias = NULL;

        if (buffer_load_layer_params(
                buf,
                layer,
                &weight,
                &bias) != 0)
        {
            /*
             * Operators without parameters, such as
             * ReLU6, GAP, and ADD, do not require
             * parameter loading.
             */
            if (layer->type == OP_CONV ||
                layer->type == OP_PW ||
                layer->type == OP_DW ||
                layer->type == OP_FC)
            {
                ESP_LOGE(
                    TAG,
                    "Failed to load parameters for layer %s",
                    layer->name);

                return;
            }
        }

        /* ====================================================
         * Operator execution
         * ==================================================== */

#if ENABLE_PROFILE

        uint64_t t0 =
            esp_timer_get_time();

#endif

        switch (layer->type)
        {
            /* ----------------------------------------------------
             * Standard convolution
             * ---------------------------------------------------- */

        case OP_CONV:
        {
            conv1d_forward(
                in_ptr,
                cur_out,
                weight,
                bias,
                layer->in_len,
                layer->param.conv.in_ch,
                layer->param.conv.out_ch,
                layer->param.conv.kernel,
                layer->param.conv.stride);

            break;
        }

            /* ----------------------------------------------------
             * Depthwise convolution
             * ---------------------------------------------------- */

        case OP_DW:
        {
            forward_profile_t op;

#if ENABLE_MULTICORE

            op =
                dw_conv1d_forward_multicore(
                    in_ptr,
                    cur_out,
                    weight,
                    bias,
                    layer->in_len,
                    layer->param.dw.channels,
                    layer->param.dw.kernel,
                    layer->param.dw.stride);

#else

            op =
                dw_conv1d_forward(
                    in_ptr,
                    cur_out,
                    weight,
                    bias,
                    layer->in_len,
                    layer->param.dw.channels,
                    layer->param.dw.kernel,
                    layer->param.dw.stride);

#endif

#if ENABLE_PROFILE

            profile->total_us =
                op.total_us;

            profile->core0_us =
                op.core0_us;

            profile->core1_us =
                op.core1_us;

            profile->sync_us =
                op.sync_us;

#endif

            break;
        }

            /* ----------------------------------------------------
             * Pointwise convolution
             * ---------------------------------------------------- */

        case OP_PW:
        {
            forward_profile_t op;

#if ENABLE_MULTICORE

            op =
                pw_conv1d_forward_multicore(
                    in_ptr,
                    cur_out,
                    weight,
                    bias,
                    layer->in_len,
                    layer->param.conv.in_ch,
                    layer->param.conv.out_ch);

#else

            op =
                pw_conv1d_forward(
                    in_ptr,
                    cur_out,
                    weight,
                    bias,
                    layer->in_len,
                    layer->param.conv.in_ch,
                    layer->param.conv.out_ch);

#endif

#if ENABLE_PROFILE

            profile->total_us =
                op.total_us;

            profile->core0_us =
                op.core0_us;

            profile->core1_us =
                op.core1_us;

            profile->sync_us =
                op.sync_us;

#endif

            break;
        }

            /* ----------------------------------------------------
             * ReLU6
             * ---------------------------------------------------- */

        case OP_RELU6:
        {
            relu6_forward(
                in_ptr,
                cur_out,
                layer->out_size);

            break;
        }

            /* ----------------------------------------------------
             * Residual addition
             * ---------------------------------------------------- */

        case OP_ADD:
        {
            add_forward(
                in_ptr,
                buf->residual,
                cur_out,
                layer->out_size);

            break;
        }

            /* ----------------------------------------------------
             * Global average pooling
             * ---------------------------------------------------- */

        case OP_GAP:
        {
            global_avg_pool1d_forward(
                in_ptr,
                cur_out,
                layer->in_len,
                layer->param.gap.channels);

            break;
        }

            /* ----------------------------------------------------
             * Fully-connected layer
             * ---------------------------------------------------- */

        case OP_FC:
        {
            dense_forward(
                in_ptr,
                cur_out,
                weight,
                bias,
                layer->param.fc.in_ch,
                layer->param.fc.out_ch);

            int is_last =
                (i ==
                 g_model_graph.num_layers - 1);

            if (is_last)
            {
                softmax(
                    cur_out,
                    cur_out,
                    layer->param.fc.out_ch);
            }

            break;
        }

            /* ----------------------------------------------------
             * Unknown operator
             * ---------------------------------------------------- */

        default:
        {
            ESP_LOGW(
                TAG,
                "unknown layer type %d",
                layer->type);

            break;
        }
        }

        /* ====================================================
         * Profiling
         * ==================================================== */

#if ENABLE_PROFILE

        /*
         * DWConv and PWConv already provide their own
         * execution-time measurements.
         *
         * Other operators use the surrounding timestamps.
         */
        if (layer->type != OP_DW &&
            layer->type != OP_PW)
        {
            uint64_t t1 =
                esp_timer_get_time();

            profile->total_us =
                t1 - t0;
        }

        s_profile.total_us +=
            profile->total_us;

        s_profile.num_layers++;

#endif

        /* ====================================================
         * Ping-pong activation buffers
         * ==================================================== */

        float *tmp =
            in_ptr;

        in_ptr =
            cur_out;

        out_ptr =
            tmp;
    }

    /* ========================================================
     * Copy final output
     * ======================================================== */

    layer_t *last =
        &g_model_graph.layers[g_model_graph.num_layers - 1];

    int out_size =
        last->out_size;

    if (in_ptr != output)
    {
        memcpy(
            output,
            in_ptr,
            sizeof(float) * out_size);
    }
}