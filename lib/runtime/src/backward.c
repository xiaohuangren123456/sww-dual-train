#include "backward.h"

void softmax_backward(const float *output, int label, float *d_output, int size)
{
    for (int i = 0; i < size; i++)
    {
        d_output[i] = output[i];
    }
    d_output[label] -= 1.0f;
}

void dense_backward(float *input, float *d_output, float *d_input, float *weight, float *d_weight, float *d_bias, int in_ch, int out_ch)
{
    for (int ic = 0; ic < in_ch; ic++)
    {
        d_input[ic] = 0.0f;
    }
    for (int oc = 0; oc < out_ch; oc++)
    {
        float grad = d_output[oc];
        d_bias[oc] = grad;
        float *wptr = weight + oc * in_ch;
        float *gwptr = d_weight + oc * in_ch;
        for (int ic = 0; ic < in_ch; ic++)
        {
            gwptr[ic] = input[ic] * grad;
            d_input[ic] += grad * wptr[ic];
        }
    }
}

void global_avg_pool1d_backward(float *d_output, float *d_input, int length, int channels)
{
    float scale = 1.0f / (float)length;
    for (int t = 0; t < length; t++)
    {
        float *din_row = &d_input[t * channels];
        for (int c = 0; c < channels; c++)
        {
            din_row[c] = d_output[c] * scale;
        }
    }
}

void relu6_backward(float *input, float *d_output, float *d_input, int size)
{
    for (int i = 0; i < size; i++)
    {
        float x = input[i];
        if (x > 0.0f && x < 6.0f)
        {
            d_input[i] = d_output[i];
        }
        else
        {
            d_input[i] = 0.0f;
        }
    }
}

void conv1d_backward(float *input, float *d_output, float *weight, float *d_weight, float *d_bias, float *d_input, int length, int in_ch, int out_ch, int kernel, int stride)
{
    int out_len = (length + stride - 1) / stride;
    int pad = kernel / 2;
    for (int oc = 0; oc < out_ch; oc++)
    {
        d_bias[oc] = 0;
        for (int ic = 0; ic < in_ch; ic++)
        {
            float *gwptr = d_weight + (oc * in_ch + ic) * kernel;
            float *wptr = weight + (oc * in_ch + ic) * kernel;
            for (int k = 0; k < kernel; k++)
            {
                float sum = 0;
                for (int t = 0; t < out_len; t++)
                {
                    int base = t * stride;
                    int in_t = base + k - pad;
                    if (in_t < 0 || in_t >= length)
                        continue;
                    float grad = d_output[t * out_ch + oc];
                    float x = input[in_t * in_ch + ic];
                    sum += x * grad;
                }
                gwptr[k] = sum;
            }
            for (int t = 0; t < out_len; t++)
            {
                int base = t * stride;
                float grad = d_output[t * out_ch + oc];
                for (int k = 0; k < kernel; k++)
                {
                    int in_t = base + k - pad;
                    if (in_t < 0 || in_t >= length)
                        continue;
                    d_input[in_t * in_ch + ic] += wptr[k] * grad;
                }
            }
        }
        for (int t = 0; t < out_len; t++)
        {
            d_bias[oc] += d_output[t * out_ch + oc];
        }
    }
}