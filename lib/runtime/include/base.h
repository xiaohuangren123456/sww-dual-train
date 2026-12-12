#ifndef BASE_H
#define BASE_H

#include <math.h>
#include "esp_log.h"

float cross_entropy_loss(float *predictions, float *targets, int size);
void one_hot(int label, float *vec, int num_classes);
int argmax(const float *x, int len);
void print_grad_stats(const char *name, const float *data, int size, const char *TAG);
#endif