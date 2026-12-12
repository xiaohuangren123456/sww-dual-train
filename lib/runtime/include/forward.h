#ifndef FORWARD_H
#define FORWARD_H

#include <math.h>
#include <float.h>
#include "base.h"
#include "string.h"
#include "stdlib.h"
#include "config.h"

void relu6_forward(float *input, float *output, int size);
void softmax(float *input, float *output, int size);
void dense_forward(float *input, float *output, float *weight, float *bias, int in_ch, int out_ch);
void add_forward(float* input1, float* input2, float* output, int size);
void conv1d_forward(float *input, float *output, float *weight, float *bias, int length, int in_ch, int out_ch, int kernel, int stride);
void global_avg_pool1d_forward(float *input, float *output, int length, int channels);

#endif