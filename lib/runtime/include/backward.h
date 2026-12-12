#ifndef BACKWARD_H
#define BACKWARD_H

#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <float.h>
#include "base.h"
#include "config.h"

void softmax_backward(const float *output, int label, float *d_output, int size);
void dense_backward(float *input, float *d_output, float *d_input, float *weight, float *d_weight, float *d_bias, int in_ch, int out_ch);
void global_avg_pool1d_backward(float *d_output, float *d_input, int length, int channels);
void relu6_backward(float *input, float *d_output, float *d_input, int size);
void conv1d_backward(float *input, float *d_output, float *weight, float *d_weight, float *d_bias, float *d_input, int length, int in_ch, int out_ch, int kernel, int stride);

#endif