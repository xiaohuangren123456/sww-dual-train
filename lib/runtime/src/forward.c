#include "forward.h"

void relu6_forward(float *input, float *output, int size)
{
    for (int i = 0; i < size; i++)
    {
        float x = input[i];
        if (x < 0.0f)
            x = 0.0f;
        if (x > 6.0f)
            x = 6.0f;
        output[i] = x;
    }
}

void softmax(float *input, float *output, int size)
{
    float max_val = input[0];
    for (int i = 1; i < size; ++i) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }
    float sum = 0;
    for (int i = 0; i < size; ++i) {
        output[i] = expf(input[i] - max_val);
        sum += output[i];
    }
    for (int i = 0; i < size; ++i) {
        output[i] /= sum;
    }
}

void dense_forward(float *input, float *output, float *weights, float *bias, int in_ch, int out_ch)
{
    for(int oc = 0; oc < out_ch; oc++)
    {
        float sum = bias[oc];
        float *wptr = &weights[oc * in_ch];
        for(int ic = 0; ic < in_ch; ic++)
        {
            sum += input[ic] * wptr[ic];
        }
        output[oc] = sum;
    }
}

void add_forward(float* input1, float* input2, float* output, int size) {
    for (int i = 0; i < size; i++) {
        output[i] = input1[i] + input2[i];
    }
}

void conv1d_forward(float *input, float *output, float *weight, float *bias, int length, int in_ch, int out_ch, int kernel, int stride)
{
    int out_len =
        (length + stride - 1) / stride;
    int pad = kernel / 2;
    for (int t = 0; t < out_len; t++)
    {
        int base = t * stride;
        for (int oc = 0; oc < out_ch; oc++)
        {
            float sum = bias ? bias[oc] : 0.0f;
            for (int ic = 0; ic < in_ch; ic++)
            {
                float *wptr = weight + (oc * in_ch + ic) * kernel;
                for (int k = 0; k < kernel; k++)
                {
                    int in_t = base + k - pad;
                    if (in_t < 0 || in_t >= length)
                    {
                        continue;
                    }
                    float x = input[in_t * in_ch + ic];
                    sum += x * wptr[k];
                }
            }
            output[t * out_ch + oc] = sum;
        }
    }
}

void global_avg_pool1d_forward(float* input, float* output, int length, int channels) {
    for(int c = 0; c < channels; c++)
    {
        output[c] = 0.0f;
    }
    for(int l = 0; l < length; l++)
    {
        float *in_row = &input[l * channels];
        for(int c = 0; c < channels; c++)
        {
            output[c] += in_row[c];
        }
    }
    float scale = 1.0f / (float)length;
    for(int c = 0; c < channels; c++)
    {
        output[c] *= scale;
    }
}
