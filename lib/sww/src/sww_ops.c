#include "sww_ops.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

#if __has_include("esp_dsp.h")
  #define SWW_HAS_ESP_DSP 1
  #include "esp_dsp.h"
#else
  #define SWW_HAS_ESP_DSP 0
#endif

/* ============================================================
 * DW Conv1D Forward / Backward (channel-first [C, T] layout)
 * ============================================================ */
void sww_dw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int C, int K)
{
    for (int c = 0; c < C; c++) {
        const float *x_c = input + c * in_len;
        const float *w_c = weight + c * K;
        float       *y_c = output + c * out_len;
        for (int t = 0; t < out_len; t++) {
            float sum;
            switch (K) {
            case 3:  sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2]; break;
            case 5:  sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2]
                         + x_c[t+3]*w_c[3] + x_c[t+4]*w_c[4]; break;
            case 10: sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2] + x_c[t+3]*w_c[3]
                         + x_c[t+4]*w_c[4] + x_c[t+5]*w_c[5] + x_c[t+6]*w_c[6] + x_c[t+7]*w_c[7]
                         + x_c[t+8]*w_c[8] + x_c[t+9]*w_c[9]; break;
            case 15: sum = x_c[t]*w_c[0] + x_c[t+1]*w_c[1] + x_c[t+2]*w_c[2] + x_c[t+3]*w_c[3]
                         + x_c[t+4]*w_c[4] + x_c[t+5]*w_c[5] + x_c[t+6]*w_c[6] + x_c[t+7]*w_c[7]
                         + x_c[t+8]*w_c[8] + x_c[t+9]*w_c[9] + x_c[t+10]*w_c[10] + x_c[t+11]*w_c[11]
                         + x_c[t+12]*w_c[12] + x_c[t+13]*w_c[13] + x_c[t+14]*w_c[14]; break;
            default: sum = 0.0f; for (int k = 0; k < K; k++) sum += x_c[t+k] * w_c[k]; break;
            }
            y_c[t] = sum;
        }
    }
}

void sww_dw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight,
    int in_len, int out_len, int C, int K)
{
    for (int c = 0; c < C; c++) {
        const float *x_c  = input    + c * in_len;
        const float *do_c = d_output + c * out_len;
        const float *w_c  = weight   + c * K;
        float       *di_c = d_input  + c * in_len;
        float       *dw_c = d_weight + c * K;

        for (int k = 0; k < K; k++) {
            float dw = 0.0f;
            for (int t = 0; t < out_len; t++) {
                dw += x_c[t + k] * do_c[t];
                di_c[t + k] += w_c[k] * do_c[t];
            }
            dw_c[k] = dw;
        }
    }
}

/* ============================================================
 * PW Conv1D Forward / Backward ([C, T] layout, no bias)
 * ============================================================ */
void sww_pw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int Ci, int Co)
{
    (void)in_len;
#if SWW_HAS_ESP_DSP
    dspm_mult_f32_aes3(weight, input, output, Co, Ci, out_len);
#else
    for (int t = 0; t < out_len; t++) {
        for (int oc = 0; oc < Co; oc++) {
            float acc = 0.0f;
            const float *w_row = weight + oc * Ci;
            for (int ic = 0; ic < Ci; ic++) {
                acc += input[ic * out_len + t] * w_row[ic];
            }
            output[oc * out_len + t] = acc;
        }
    }
#endif
}

void sww_pw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight,
    int in_len, int out_len, int Ci, int Co)
{
    (void)in_len;

    /* dWeight: 4-way oc tiling to reuse input[ic, t] */
    int oc = 0;
    for (; oc + 3 < Co; oc += 4) {
        const float *do0 = d_output + (oc + 0) * out_len;
        const float *do1 = d_output + (oc + 1) * out_len;
        const float *do2 = d_output + (oc + 2) * out_len;
        const float *do3 = d_output + (oc + 3) * out_len;
        float *dw0 = d_weight + (oc + 0) * Ci;
        float *dw1 = d_weight + (oc + 1) * Ci;
        float *dw2 = d_weight + (oc + 2) * Ci;
        float *dw3 = d_weight + (oc + 3) * Ci;
        for (int ic = 0; ic < Ci; ic++) {
            const float *inp_row = input + ic * out_len;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int t = 0; t < out_len; t++) {
                float x = inp_row[t];
                s0 += do0[t] * x;
                s1 += do1[t] * x;
                s2 += do2[t] * x;
                s3 += do3[t] * x;
            }
            dw0[ic] = s0;
            dw1[ic] = s1;
            dw2[ic] = s2;
            dw3[ic] = s3;
        }
    }
    for (; oc < Co; oc++) {
        float *dw_row = d_weight + oc * Ci;
        const float *do_row = d_output + oc * out_len;
        for (int ic = 0; ic < Ci; ic++) {
            const float *inp_row = input + ic * out_len;
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                sum += do_row[t] * inp_row[t];
            }
            dw_row[ic] = sum;
        }
    }

    /* dInput: oc -> ic -> t sequential weight read, contiguous dInput/dOutput */
    memset(d_input, 0, (size_t)Ci * out_len * sizeof(float));
    for (int o = 0; o < Co; o++) {
        const float *do_row = d_output + o * out_len;
        const float *w_row  = weight + o * Ci;
        for (int ic = 0; ic < Ci; ic++) {
            float wv = w_row[ic];
            float *di_row = d_input + ic * out_len;
            for (int t = 0; t < out_len; t++) {
                di_row[t] += wv * do_row[t];
            }
        }
    }
}

/* ============================================================
 * BatchNorm Forward / Backward ([C, T] layout, frozen running stats)
 * ============================================================ */
void sww_bn_forward(
    const float *input, float *output,
    const float *gamma, const float *beta,
    const float *mean, const float *var,
    float *bn_invstd, float eps, int len, int C)
{
    for (int c = 0; c < C; c++) {
        float inv_s = 1.0f / sqrtf(var[c] + eps);
        if (bn_invstd) bn_invstd[c] = inv_s;
        float scale  = gamma[c] * inv_s;
        float offset = beta[c] - mean[c] * scale;
        const float *x_c = input + c * len;
        float       *y_c = output + c * len;
        for (int t = 0; t < len; t++) {
            y_c[t] = x_c[t] * scale + offset;
        }
    }
}

void sww_bn_backward(
    const float *input, const float *d_output,
    const float *gamma, const float *mean, const float *var,
    const float *bn_invstd,
    float *d_input, float *d_gamma, float *d_beta,
    float eps, int len, int C)
{
    for (int c = 0; c < C; c++) {
        float inv_s = bn_invstd ? bn_invstd[c] : 1.0f / sqrtf(var[c] + eps);
        float scale = gamma[c] * inv_s;
        float m     = mean[c];
        const float *x_c  = input    + c * len;
        const float *do_c = d_output + c * len;
        float       *di_c = d_input  + c * len;

        float dgamma = 0.0f, dbeta = 0.0f;
        for (int t = 0; t < len; t++) {
            float do_val = do_c[t];
            float norm   = (x_c[t] - m) * inv_s;
            dgamma += do_val * norm;
            dbeta  += do_val;
            di_c[t] = do_val * scale;
        }
        d_gamma[c] = dgamma;
        d_beta[c]  = dbeta;
    }
}

/* ============================================================
 * ReLU Forward / Backward
 * ============================================================ */
void sww_relu_forward(const float *input, float *output, int size)
{
    for (int i = 0; i < size; i++) {
        output[i] = input[i] > 0.0f ? input[i] : 0.0f;
    }
}

void sww_relu_backward(const float *input, const float *d_output,
                       float *d_input, int size)
{
    for (int i = 0; i < size; i++) {
        d_input[i] = input[i] > 0.0f ? d_output[i] : 0.0f;
    }
}

/* ============================================================
 * Dense Forward / Backward
 * ============================================================ */
void sww_fc_forward(const float *input, float *output,
                    const float *weight, const float *bias, int Ci, int Co)
{
    for (int oc = 0; oc < Co; oc++) {
        const float *w_row = weight + oc * Ci;
        float sum = bias ? bias[oc] : 0.0f;
        for (int ic = 0; ic < Ci; ic++) {
            sum += input[ic] * w_row[ic];
        }
        output[oc] = sum;
    }
}

void sww_fc_backward(const float *input, const float *d_output,
                     float *d_input, const float *weight,
                     float *d_weight, float *d_bias, int Ci, int Co)
{
    for (int oc = 0; oc < Co; oc++) {
        d_bias[oc] = d_output[oc];
        float *dw_row = d_weight + oc * Ci;
        float do_val = d_output[oc];
        for (int ic = 0; ic < Ci; ic++) {
            dw_row[ic] = do_val * input[ic];
        }
    }

    for (int ic = 0; ic < Ci; ic++) {
        float sum = 0.0f;
        for (int oc = 0; oc < Co; oc++) {
            sum += d_output[oc] * weight[oc * Ci + ic];
        }
        d_input[ic] = sum;
    }
}

/* ============================================================
 * Softmax & Fused Softmax + CrossEntropy
 * ============================================================ */
void sww_softmax_forward(const float *input, float *output, int size)
{
    float mx = input[0];
    for (int i = 1; i < size; i++) {
        if (input[i] > mx) mx = input[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        output[i] = expf(input[i] - mx);
        sum += output[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        output[i] *= inv;
    }
}

float sww_softmax_cross_entropy(const float *logits, int label, float *dlogits)
{
    int size = NUM_CLASSES;

    float mx = logits[0];
    for (int i = 1; i < size; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        dlogits[i] = expf(logits[i] - mx);
        sum += dlogits[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < size; i++) {
        dlogits[i] *= inv;
    }

    float loss = -(logits[label] - mx) + logf(sum);
    dlogits[label] -= 1.0f;

    return loss;
}
