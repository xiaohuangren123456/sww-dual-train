#ifndef SWW_RUNTIME_H
#define SWW_RUNTIME_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"
#include "sww_config.h"
#include "sww_model_loader.h"   /* sww_layer_t / sww_model_graph_t 在这里 */

typedef struct {
    /* forward 输出 + backward d_output/d_input 循环使用 */
    float *ping_pong_A;
    float *ping_pong_B;
    int    ping_pong_size;      /* = max(layers[i].out_size) */
    int    ping_pong_which;     /* 当前"谁是最新的" (0=A, 1=B) */

    /* 每层 saved_input 独立区域, backward 按逆序消费
     * saved_inputs_pool + 每层 saved_offset (runtime_init 时算好) */
    float *saved_inputs_pool;

    /* Dropout mask (训练 only, 每层和 output 同长度) */
    float *dropout_mask_pool;

    /* 梯度, 和 model->weights_psram 1:1 顺序对应 */
    float *gradients_pool;

    /* Adam optimizer states */
    float *adam_m;
    float *adam_v;

    /* BN layer 每层 [C] floats, 存本次 forward 的 invstd (backward 要用).
     * 训练/推理 forward 都写它, 不修改 mean/var 数组 (保护 running stats). */
    float *bn_invstd_pool;

    /* 统计 (debug, 都是真实分配的字节数) */
    size_t total_saved_inputs_bytes;   /* saved_inputs_pool 真实 bytes */
    size_t total_mask_bytes;            /* dropout_mask_pool 真实 bytes */
    size_t total_gradients_bytes;       /* gradients_pool 真实 bytes */
    size_t total_runtime_bytes;         /* runtime 全部真实 bytes (不含 weights) */

    /* 训练期统计 */
    size_t adam_elem_count;             /* Adam states 的 float 元素数 (= gradient 元素数) */
    size_t peak_internal_bytes;         /* 初始化后内部 SRAM used peak */
} sww_runtime_t;

extern sww_runtime_t g_sww_runtime;

/* ============================================================
 * API
 * ============================================================ */

/* 一次性分配所有 runtime buffer, 填充每层 rt 指针 (input/dropout_mask/output 默认指向).
 * model: model_loader_init() 已经填好 layers[].type / in_size / out_size / p.* 指针. */
esp_err_t sww_runtime_init(sww_model_graph_t *model);

/* 释放所有 runtime buffer, 同步清理 model->gradients_psram / adam_m / adam_v */
void sww_runtime_deinit(void);

/* ---------- forward 流程控制 ---------- */

/* forward 开始:
 *   - 把 input_sample memcpy 到 DW0 的 saved_input 区域
 *   - 初始化 pingpong (DW0 output 写到 ping_pong_B)
 *   - 后续每层 forward 算子直接 layers[i].rt.input 读, layers[i].rt.output 写 */
void sww_runtime_forward_start(const float *input_sample, int input_len);

/* forward 每层结束后调用:
 *   - 把当前层 output memcpy → 下一层 saved_input
 *   - 下一层 output = 另一个 pingpong */
void sww_runtime_forward_end_layer(int layer_idx);

/* forward 完成: 取 Softmax 层 output 指针 */
const float* sww_runtime_forward_get_output(void);

/* ---------- backward 流程控制 ---------- */

/* backward 开始: 把 dLoss/dLogits 拷到 Softmax 层 rt.input 所在的 pingpong 位置 */
void sww_runtime_backward_start(float *dlogits /* [NUM_CLASSES] */);

/* backward 每层结束后调用: 切换 pingpong, 让本层 d_input 成为下一层 d_output */
void sww_runtime_backward_end_layer(int layer_idx);

/* ---------- 调试 ---------- */
void sww_runtime_dump_info(void);

#endif /* SWW_RUNTIME_H */
