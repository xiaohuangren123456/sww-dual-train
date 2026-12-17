#ifndef SWW_OPS_H
#define SWW_OPS_H

#include <stdint.h>
#include <stdbool.h>
#include "sww_config.h"

/* DW Conv1D Forward: depthwise, valid padding, stride=1 */
void sww_dw_conv1d_forward(
    const float *input,
    float       *output,
    const float *weight,
    int          in_len,
    int          out_len,
    int          C,
    int          K);

/* DW Conv1D Backward: dInput + dWeight (no bias) */
void sww_dw_conv1d_backward(
    const float *input,
    const float *d_output,
    const float *weight,
    float       *d_input,
    float       *d_weight,
    int          in_len,
    int          out_len,
    int          C,
    int          K);

/* PW Conv1D Forward: 1x1 conv (no bias) */
void sww_pw_conv1d_forward(
    const float *input,
    float       *output,
    const float *weight,
    int          in_len,
    int          out_len,
    int          Ci,
    int          Co);

/* PW Conv1D Backward: dWeight (Co) + dInput (Ci) */
void sww_pw_conv1d_backward(
    const float *input,
    const float *d_output,
    const float *weight,
    float       *d_input,
    float       *d_weight,
    int          in_len,
    int          out_len,
    int          Ci,
    int          Co);

/* BatchNormalization Forward (uses running mean/var) */
void sww_bn_forward(
    const float *input,
    float       *output,
    const float *gamma,
    const float *beta,
    const float *mean,
    const float *var,
    float       *bn_invstd,
    float        eps,
    int          len,
    int          C);

/* BatchNormalization Backward (frozen running mean/var; computes dInput, dgamma, dbeta) */
void sww_bn_backward(
    const float *input,
    const float *d_output,
    const float *gamma,
    const float *mean,
    const float *var,
    const float *bn_invstd,
    float       *d_input,
    float       *d_gamma,
    float       *d_beta,
    float        eps,
    int          len,
    int          C);

/* ReLU Forward / Backward: y = max(0, x) */
void sww_relu_forward(const float *input, float *output, int size);
void sww_relu_backward(const float *input, const float *d_output,
                       float *d_input, int size);

/* Dense / Fully Connected Forward / Backward */
void sww_fc_forward(const float *input, float *output,
                    const float *weight, const float *bias, int Ci, int Co);
void sww_fc_backward(const float *input, const float *d_output,
                     float *d_input, const float *weight,
                     float *d_weight, float *d_bias, int Ci, int Co);

/* Numerically stable Softmax */
void sww_softmax_forward(const float *input, float *output, int size);

/* Fused Softmax + Cross-Entropy loss; writes dlogits = softmax - one_hot(label) */
float sww_softmax_cross_entropy(const float *logits, int label, float *dlogits);

#endif /* SWW_OPS_H */
