#ifndef SWW_OPS_H
#define SWW_OPS_H

#include <math.h>
#include <string.h>
#include <stdbool.h>
#include "sww_config.h"

/* ============================================================
 * DW Conv1D Forward — Depthwise, valid padding, stride=1
 * weight: [C, K] row-major
 *   out_len = in_len - K + 1
 *   output[t*C + c] = sum_{k} input[(t+k)*C + c] * weight[c*K + k]
 * ============================================================ */
void sww_dw_conv1d_forward(
    const float *input,     /* [in_len * C]  */
    float       *output,    /* [out_len * C] */
    const float *weight,    /* [C * K]       */
    int          in_len,
    int          out_len,
    int          C,
    int          K);

/* DW Backward: dInput + dWeight (DW 无 bias, 不传 d_bias) */
void sww_dw_conv1d_backward(
    const float *input,     /* [in_len * C]  forward 输入 (saved_inputs_pool) */
    const float *d_output,  /* [out_len * C] 来自下一层 */
    const float *weight,    /* [C * K]       */
    float       *d_input,   /* [in_len * C] 清零后传入 */
    float       *d_weight,  /* [C * K]       清零后传入 */
    int          in_len,
    int          out_len,
    int          C,
    int          K);

/* ============================================================
 * PW Conv1D Forward — 1×1 conv = 矩阵乘 (无 bias)
 * weight: [Co, Ci] row-major
 *   output[t*Co + oc] = sum_{ic} input[t*Ci + ic] * weight[oc*Ci + ic]
 * ============================================================ */
void sww_pw_conv1d_forward(
    const float *input,     /* [in_len * Ci]  */
    float       *output,    /* [out_len * Co] */
    const float *weight,    /* [Co * Ci]      */
    int          in_len,
    int          out_len,
    int          Ci,
    int          Co);

/* PW Backward: dWeight 按 Co 分块, dInput 按 Ci 分块 (partition 依据) */
void sww_pw_conv1d_backward(
    const float *input,     /* [in_len * Ci] saved */
    const float *d_output,  /* [out_len * Co]      */
    const float *weight,    /* [Co * Ci]           */
    float       *d_input,   /* [in_len * Ci] 清零  */
    float       *d_weight,  /* [Co * Ci]      清零 */
    int          in_len,
    int          out_len,
    int          Ci,
    int          Co);

/* ============================================================
 * BatchNorm 1D Forward
 *   训练: 算 batch mean/var → normalize → affine
 *   推理: 用 running mean/var → normalize → affine
 *   eps 存 gamma/beta/mean/var 的调用者层里
 *   bn_invstd 可选输出 (backward 要用, 可以在 BN 层 rt 里存)
 * ============================================================ */
void sww_bn_forward(
    const float *input,     /* [len * C]   */
    float       *output,    /* [len * C]   */
    const float *gamma,     /* [C] scale   */
    const float *beta,      /* [C] shift   */
    const float *mean,      /* [C] running mean */
    const float *var,       /* [C] running var  */
    float       *bn_invstd, /* [C] 可选输出 1/sqrt(var+eps), backward 用, 传 NULL 不算 */
    float        eps,
    int          len,
    int          C);

/* BN Backward — 完整 (dgamma/dbeta/dInput)
 * batch_size=1 时使用 running mean/var (冻结统计量):
 *   BN 退化为仿射 y = x * scale + offset, dInput = dOutput * scale,
 *   同时计算 dgamma / dbeta 供优化器更新.
 * ============================================================ */
void sww_bn_backward(
    const float *input,     /* [len * C] saved */
    const float *d_output,  /* [len * C]       */
    const float *gamma,     /* [C]             */
    const float *mean,      /* [C] running     */
    const float *var,       /* [C] running     */
    const float *bn_invstd, /* [C] forward 存的, NULL 就用 var 重算 */
    float       *d_input,   /* [len * C]       */
    float       *d_gamma,   /* [C]             */
    float       *d_beta,    /* [C]             */
    float        eps,
    int          len,
    int          C);

/* ============================================================
 * ReLU — y = max(0, x)  (in-place safe)
 * ============================================================ */
void sww_relu_forward(const float *input, float *output, int size);
void sww_relu_backward(const float *input, const float *d_output,
                       float *d_input, int size);

/* ============================================================
 * Dropout — 训练 only
 *   output = input * mask / (1-rate)
 *   mask 保存供 backward 使用. 推理时 mask 全 1.
 *   sww_dropout_forward_mask() 直接用给定 mask (dual 时先分配好)
 * ============================================================ */
void sww_dropout_forward(const float *input, float *output,
                         float *mask, int size, float rate);
void sww_dropout_backward(const float *d_output, float *d_input,
                          const float *mask, int size, float inv_keep);

/* ============================================================
 * Dense / Fully Connected
 *   output[oc] = sum_{ic} input[ic] * weight[oc * Ci + ic] + bias[oc]
 *   weight: [Co, Ci] row-major
 * ============================================================ */
void sww_fc_forward(const float *input, float *output,
                    const float *weight, const float *bias, int Ci, int Co);

/* FC Backward: 和 Dualcore dense_backward 一致 */
void sww_fc_backward(const float *input, const float *d_output,
                      float *d_input, const float *weight,
                      float *d_weight, float *d_bias, int Ci, int Co);

/* ============================================================
 * Softmax (数值稳定) — softmax(logits, axis=1, each row)
 * ============================================================ */
void sww_softmax_forward(const float *input, float *output, int size);

/* ============================================================
 * Softmax + CrossEntropy 合并算子
 *   loss = -log(softmax(logits)[label])
 *   同时输出 dlogits (dLoss/dLogits = softmax - one_hot)
 * ============================================================ */
float sww_softmax_cross_entropy(const float *logits, int label, float *dlogits);

#endif /* SWW_OPS_H */
