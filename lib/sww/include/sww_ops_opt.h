#ifndef SWW_OPS_OPT_H
#define SWW_OPS_OPT_H

#include "sww_ops.h"   /* 复用类型定义 */
#include "sww_config.h"
#include <stdbool.h>

/* ==== DW Conv1D 通道优先 [C, T] ==== */
void sww_opt_dw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int T, int out_len, int C, int K);
void sww_opt_dw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight, float *d_bias,
    int T, int out_len, int C, int K);

/* ==== PW Conv1D ==== */
void sww_opt_pw_conv1d_forward(
    const float *input_TC, float *output_TC, const float *weight_transposed,
    const float *bias,
    int in_len, int out_len, int Ci, int Co);
void sww_opt_pw_conv1d_backward(
    const float *input_TC, const float *d_output_TC, const float *weight_original,
    float *d_input_TC, float *d_weight, float *d_bias,
    int in_len, int out_len, int Ci, int Co);

/* ==== BN ==== */
void sww_opt_bn_forward(
    const float *input, float *output,
    const float *gamma, const float *beta,
    const float *mean, const float *var,
    float *bn_invstd, float eps, int len, int C, bool training);
void sww_opt_bn_backward(
    const float *input, const float *d_output,
    const float *gamma, const float *mean, const float *var,
    const float *bn_invstd,
    float *d_input, float *d_gamma, float *d_beta,
    float eps, int len, int C);

/* ==== FC ==== */
void sww_opt_fc_forward(
    const float *input, float *output,
    const float *weight, const float *bias, int Ci, int Co);
void sww_opt_fc_backward(
    const float *input, const float *d_output,
    float *d_input, const float *weight,
    float *d_weight, float *d_bias, int Ci, int Co);

/* ==== Softmax ==== */
void sww_opt_softmax_forward(const float *input, float *output, int size);

/* ==== ReLU ==== */
void sww_opt_relu_forward(const float *input, float *output, int size);

#endif /* SWW_OPS_OPT_H */
