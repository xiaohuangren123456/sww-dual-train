#include "sww_ops.h"
#include <stdlib.h>
#include "esp_random.h"

/* ============================================================
 * DW Conv1D Forward
 * ------------------------------------------------------------
 * 每个通道独立做 1D valid conv (stride=1)
 * K 很小 (3/5/10/15), 编译器 -O2 自动展开.
 * 内层循环按 time 走, 内层再按 K 累加 (cache-friendly).
 * ============================================================ */
void sww_dw_conv1d_forward(
    const float *input, float *output, const float *weight,
    int in_len, int out_len, int C, int K)
{
    for (int c = 0; c < C; c++) {
        const float *x_ptr = input + c;        /* channel c 起始 */
        const float *w_ptr = weight + c * K;   /* weight[c, :]  */
        float *y_ptr = output + c;             /* 输出 channel c */
        for (int t = 0; t < out_len; t++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) {
                sum += x_ptr[(t + k) * C] * w_ptr[k];
            }
            y_ptr[t * C] = sum;
        }
    }
}

/* DW Conv1D Backward — per-channel 独立, 天然可分. DW 无 bias, 不算 dBias. */
void sww_dw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight,
    int in_len, int out_len, int C, int K)
{
    /* dInput & dWeight — per channel 独立 */
    for (int c = 0; c < C; c++) {
        const float *x_ptr   = input    + c;
        const float *do_ptr  = d_output + c;
        const float *w_ptr   = weight   + c * K;
        float       *di_ptr  = d_input  + c;
        float       *dw_ptr  = d_weight + c * K;

        for (int k = 0; k < K; k++) {
            float dw_sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                /* dWeight[c, k] = sum_t input[t+k, c] * d_output[t, c] */
                dw_sum += x_ptr[(t + k) * C] * do_ptr[t * C];
                /* dInput[t+k, c] += weight[c, k] * d_output[t, c] */
                di_ptr[(t + k) * C] += w_ptr[k] * do_ptr[t * C];
            }
            dw_ptr[k] = dw_sum;
        }
    }
}

/* ============================================================
 * PW Conv1D Forward — 矩阵乘 [Co, Ci] × [Ci, out_len] + bias
 * ------------------------------------------------------------
 * output[t, oc] = sum_ic input[t, ic] * w[oc, ic] + bias[oc]
 * 内层按 out_len (t) 走, 内层再按 Ci 累加.
 * weight 按 [Co, Ci] row-major 存: w[oc * Ci + ic]
 * ============================================================ */
void sww_pw_conv1d_forward(
    const float *input, float *output, const float *weight, const float *bias,
    int in_len, int out_len, int Ci, int Co)
{
    /* out_len == in_len 对于 valid padding 的 PW conv 总成立 (1×1 不改变 time 维) */
    /* 但仍保留两个参数以兼容 future 不相等情况 */
    for (int oc = 0; oc < Co; oc++) {
        float *y_row = output + oc;
        const float *w_row = weight + oc * Ci;
        float b = bias ? bias[oc] : 0.0f;

        for (int t = 0; t < out_len; t++) {
            const float *x_row = input + t * Ci;
            float sum = b;
            for (int ic = 0; ic < Ci; ic++) {
                sum += x_row[ic] * w_row[ic];
            }
            y_row[t * Co] = sum;
        }
    }
}

/* PW Conv1D Backward — partition 依据不同维度的关键实现 */
void sww_pw_conv1d_backward(
    const float *input, const float *d_output, const float *weight,
    float *d_input, float *d_weight, float *d_bias,
    int in_len, int out_len, int Ci, int Co)
{
    /* dBias[oc] = sum_t d_output[t, oc] (PW 无 bias 时 d_bias=NULL 跳过) */
    if (d_bias) {
        for (int oc = 0; oc < Co; oc++) {
            float b = 0.0f;
            for (int t = 0; t < out_len; t++) {
                b += d_output[t * Co + oc];
            }
            d_bias[oc] = b;
        }
    }

    /* dWeight[oc, ic] = sum_t d_output[t, oc] * input[t, ic]
     * 按 oc 分块, 双核可并行 (dual_pw_weight_backward 按 Co/2 切) */
    for (int oc = 0; oc < Co; oc++) {
        float *dw_row = d_weight + oc * Ci;
        for (int ic = 0; ic < Ci; ic++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                sum += d_output[t * Co + oc] * input[t * Ci + ic];
            }
            dw_row[ic] = sum;
        }
    }

    /* dInput[t, ic] = sum_oc d_output[t, oc] * weight[oc, ic]
     * 按 ic 分块, 双核可并行 (dual_pw_input_backward 按 Ci/2 切)
     * 这是论文核心贡献点: dWeight 和 dInput 不同轴, 避免 cross-core write conflict */
    for (int t = 0; t < in_len; t++) {
        const float *do_row = d_output + t * Co;
        for (int ic = 0; ic < Ci; ic++) {
            float sum = 0.0f;
            for (int oc = 0; oc < Co; oc++) {
                sum += do_row[oc] * weight[oc * Ci + ic];
            }
            d_input[t * Ci + ic] = sum;
        }
    }
}

/* ============================================================
 * BatchNorm Forward
 * ------------------------------------------------------------
 * 训练: 逐通道算 batch mean & var, normalize, affine.
 *   gamma/callers/mean/var 指向层内数组.
 *   invstd[c] = 1/sqrt(var[c] + eps), backward 需要, 可选输出.
 * 推理: 直接用 running mean/var, 不计算 batch stats.
 * ============================================================ */
void sww_bn_forward(
    const float *input, float *output,
    const float *gamma, const float *beta,
    const float *mean, const float *var,
    float *bn_invstd, float eps, int len, int C, bool training)
{
    if (training) {
        /* --- Phase 1: 逐通道算 batch mean & var (局部变量, 不写回) --- */
        /* mean/var 数组是 running stats (推理用), 训练时绝不能覆盖 */
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int t = 0; t < len; t++) {
                sum += input[t * C + c];
            }
            float batch_mean = sum / (float)len;

            float v = 0.0f;
            for (int t = 0; t < len; t++) {
                float d = input[t * C + c] - batch_mean;
                v += d * d;
            }
            float batch_var = v / (float)len;

            float inv_s = 1.0f / sqrtf(batch_var + eps);
            if (bn_invstd) bn_invstd[c] = inv_s;  /* backward 用这个 */

            float scale  = gamma[c] * inv_s;
            float offset = beta[c] - batch_mean * scale;

            for (int t = 0; t < len; t++) {
                float x = input[t * C + c];
                output[t * C + c] = x * scale + offset;
            }
        }
    } else {
        /* --- 推理: 直接用 running mean/var ---
         * 计算顺序对齐 TF fused_batch_norm:
         *   scale[c]  = gamma[c] * rsqrt(var[c] + eps)
         *   offset[c] = beta[c] - mean[c] * scale[c]
         *   out[t,c]  = in[t,c] * scale[c] + offset[c]
         * 先按通道预计算 scale/offset, 再逐元素做 FMA-friendly 运算 */
        for (int c = 0; c < C; c++) {
            float inv_s = 1.0f / sqrtf(var[c] + eps);
            if (bn_invstd) bn_invstd[c] = inv_s;
            float scale  = gamma[c] * inv_s;      /* gamma / sqrt(var+eps) */
            float offset = beta[c] - mean[c] * scale;  /* beta - mean * gamma / sqrt(var+eps) */
            for (int t = 0; t < len; t++) {
                float x = input[t * C + c];
                output[t * C + c] = x * scale + offset;
            }
        }
    }
}

/* BN Backward
 * ------------------------------------------------------------
 * ★ eval 模式 (training=false, 用 running mean/var, 单样本 SGD) ★
 * BN forward = 纯仿射: y[t,c] = x[t,c] * scale[c] + offset[c]
 *   scale[c]  = gamma[c] / sqrt(running_var[c] + eps)
 *   offset[c] = beta[c] - running_mean[c] * scale[c]
 * BN backward (纯仿射层, 无交叉项):
 *   dInput[t,c] = dOutput[t,c] * scale[c]
 *   dgamma[c]   = Σ_t dOutput[t,c] * norm[t,c]
 *   dbeta[c]    = Σ_t dOutput[t,c]
 *   norm[t,c]   = (input[t,c] - running_mean[c]) / sqrt(running_var[c] + eps)
 *
 * ★ training 模式 (batch stats) ★
 * BN backward 有交叉项, dInput 和整个 batch 的 d_output 求和耦合,
 * 只有 batch_size→∞ 时才收敛到 eval 公式.
 *   dInput[t,c] = (gamma[c] * inv_s[c] / len) * (
 *       len * d_output[t,c]
 *     - Σ_{t'} d_output[t',c]
 *     - norm[t,c] * Σ_{t'} d_output[t',c] * norm[t',c])
 * ============================================================ */
void sww_bn_backward(
    const float *input, const float *d_output,
    const float *gamma, const float *mean, const float *var,
    const float *bn_invstd,
    float *d_input, float *d_gamma, float *d_beta,
    float eps, int len, int C, bool training)
{
    for (int c = 0; c < C; c++) {
        float inv_s = bn_invstd ? bn_invstd[c] : 1.0f / sqrtf(var[c] + eps);
        float scale = gamma[c] * inv_s;     // 和 forward eval scale 完全一致
        float m     = mean[c];

        /* Phase 1: 逐 t reduce, 算 dgamma, dbeta (两种模式都一样) */
        float dgamma_c  = 0.0f;
        float dbeta_c   = 0.0f;
        float sum_dout  = 0.0f;
        float sum_n_do  = 0.0f;   // Σ d_output * norm — training 模式交叉项要用

        if (training) {
            for (int t = 0; t < len; t++) {
                float do_val = d_output[t * C + c];
                float norm   = (input[t * C + c] - m) * inv_s;
                dgamma_c += do_val * norm;
                dbeta_c  += do_val;
                sum_dout += do_val;
                sum_n_do += do_val * norm;
            }
        } else {
            /* eval 模式: 不需要 sum_dout / sum_n_do (没有交叉项) */
            for (int t = 0; t < len; t++) {
                float do_val = d_output[t * C + c];
                float norm   = (input[t * C + c] - m) * inv_s;
                dgamma_c += do_val * norm;
                dbeta_c  += do_val;
            }
        }

        d_gamma[c] = dgamma_c;
        d_beta[c]  = dbeta_c;

        /* Phase 2: dInput */
        if (training) {
            /* training 模式: 完整交叉项公式 */
            float inv_len = 1.0f / (float)len;
            float coeff   = scale * inv_len;
            for (int t = 0; t < len; t++) {
                float do_val = d_output[t * C + c];
                float norm   = (input[t * C + c] - m) * inv_s;
                d_input[t * C + c] = coeff * (len * do_val - sum_dout - norm * sum_n_do);
            }
        } else {
            /* eval 模式: 纯仿射 dInput = dOutput * scale (无交叉项!) */
            for (int t = 0; t < len; t++) {
                d_input[t * C + c] = d_output[t * C + c] * scale;
            }
        }
    }
}

/* BN Backward (per-channel, 无 reduce point) — 和上面一样, 因为 C 维度天然独立.
 * 双核 partition 时直接按 C 分块 (dual_bn_backward 里实现). */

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
 * Dropout — 纯 0/1 mask, inverted dropout (训练时缩放 inv_keep)
 * ------------------------------------------------------------
 * mask 只有 0.0 (drop) 或 1.0 (keep), 纯布尔语义.
 * inv_keep = 1/(1-rate) 是 forward/backward 显式乘的缩放因子.
 * 和 Keras Dropout(rate=0.2) 完全对齐.
 * ============================================================ */
void sww_dropout_forward(const float *input, float *output,
                         float *mask, int size, float rate)
{
    float inv_keep = 1.0f / (1.0f - rate);
    for (int i = 0; i < size; i++) {
        if ((esp_random() & 0x7FFFFFFF) < (uint32_t)(rate * 0x7FFFFFFF)) {
            mask[i] = 0.0f;               /* drop */
            output[i] = 0.0f;
        } else {
            mask[i] = 1.0f;               /* keep — 纯 0/1, 不带缩放 */
            output[i] = input[i] * inv_keep;   /* inv_keep 只乘一次 */
        }
    }
}

void sww_dropout_forward_with_mask(const float *input, float *output,
                                   const float *mask, int size, float inv_keep)
{
    /* mask 是 0/1, 乘一次 inv_keep */
    for (int i = 0; i < size; i++) {
        output[i] = input[i] * mask[i] * inv_keep;
    }
}

void sww_dropout_backward(const float *d_output, float *d_input,
                          const float *mask, int size, float inv_keep)
{
    /* 和 forward 对称: mask 0/1, 乘一次 inv_keep */
    for (int i = 0; i < size; i++) {
        d_input[i] = d_output[i] * mask[i] * inv_keep;
    }
}

/* ============================================================
 * Dense Forward / Backward
 * ------------------------------------------------------------
 * weight: [Co, Ci] row-major  (和 export_all.py 的 fc_w 一致)
 * bias:   [Co]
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
    /* dBias[oc] = d_output[oc] */
    for (int oc = 0; oc < Co; oc++) {
        d_bias[oc] = d_output[oc];
    }

    /* dWeight[oc, ic] = d_output[oc] * input[ic]
     * 按 oc 分块, 可并行 */
    for (int oc = 0; oc < Co; oc++) {
        float *dw_row = d_weight + oc * Ci;
        float do_val = d_output[oc];
        for (int ic = 0; ic < Ci; ic++) {
            dw_row[ic] = do_val * input[ic];
        }
    }

    /* dInput[ic] = sum_oc d_output[oc] * weight[oc, ic]
     * 按 ic 分块, 可并行 (dual 实现) */
    for (int ic = 0; ic < Ci; ic++) {
        float sum = 0.0f;
        for (int oc = 0; oc < Co; oc++) {
            sum += d_output[oc] * weight[oc * Ci + ic];
        }
        d_input[ic] = sum;
    }
}

/* ============================================================
 * Softmax — 数值稳定版 (减 max 防 overflow)
 * ------------------------------------------------------------
 * output[i] = exp(x[i] - max(x)) / sum_j exp(x[j] - max(x))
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

/* ============================================================
 * Softmax + CrossEntropy 合并算子
 * ------------------------------------------------------------
 * loss = -log(softmax(logits)[label])
 * dlogits[i] = softmax(logits)[i] - (i == label ? 1 : 0)
 * 这是 Softmax + CE 的经典反传 (因为 Softmax + CE 的雅可比和 one_hot 直接相减)
 * ============================================================ */
float sww_softmax_cross_entropy(const float *logits, int label, float *dlogits)
{
    int size = NUM_CLASSES;

    /* softmax */
    float mx = logits[0];
    for (int i = 1; i < size; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    float sum = 0.0f;
    for (int i = 0; i < size; i++) {
        dlogits[i] = expf(logits[i] - mx);  /* 复用 dlogits 做临时 softmax 存储 */
        sum += dlogits[i];
    }
    float inv = 1.0f / sum;
    float prob_label;
    for (int i = 0; i < size; i++) {
        dlogits[i] *= inv;
    }
    prob_label = dlogits[label];

    /* loss = -log(softmax[label]) = -(logits[label] - mx) + log(sum_exp) */
    float log_sum_exp = logf(sum) + mx;  /* 数值稳定的 log(sum(exp)) */
    float loss = -(logits[label] - mx) + log_sum_exp;
    (void)prob_label;  /* dlogits 已被覆盖成 softmax 概率 */

    /* dlogits[i] = softmax[i] - one_hot[i]
     * (dlogits 前一步已经是 softmax 概率) */
    dlogits[label] -= 1.0f;

    return loss;
}
