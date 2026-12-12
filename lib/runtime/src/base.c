#include "base.h"

float cross_entropy_loss(float *predictions, float *targets, int size)
{
    float loss = 0.0f;
    const float epsilon = 1e-7f;
    for (int i = 0; i < size; i++)
    {
        float pred = predictions[i];
        pred = fmaxf(epsilon, fminf(1.0f - epsilon, pred));
        loss -= targets[i] * logf(pred);
    }
    return loss;
}

void one_hot(int label, float *vec, int num_classes)
{
    for (int i = 0; i < num_classes; i++)
    {
        vec[i] = 0.0f;
    }
    vec[label] = 1.0f;
}

int argmax(const float *x, int len)
{
    int max_idx = 0;
    float max_val = x[0];

    for (int i = 1; i < len; i++)
    {
        if (x[i] > max_val)
        {
            max_val = x[i];
            max_idx = i;
        }
    }
    return max_idx;
}

void print_grad_stats(const char *name, const float *data, int size, const char *TAG)
{
    if (!data || size <= 0)
    {
        return;
    }
    float sum = 0.0f;
    float minv = data[0];
    float maxv = data[0];
    for (int i = 0; i < size; i++)
    {
        float v = data[i];
        sum += v;
        if (v < minv)
            minv = v;
        if (v > maxv)
            maxv = v;
    }
    ESP_LOGI(
        TAG,
        "[GRAD] %s | size=%d mean=%.6e min=%.6e max=%.6e",
        name,
        size,
        sum / size,
        minv,
        maxv);
}