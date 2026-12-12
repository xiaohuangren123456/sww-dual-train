#ifndef SWW_CONFIG_H
#define SWW_CONFIG_H

/* --- Layer 类型 --- */
typedef enum {
    OP_DW       = 0,   // Depthwise Conv1D, valid pad, no bias
    OP_PW       = 1,   // Pointwise Conv1D (1x1), no bias
    OP_BN       = 2,   // BatchNormalization
    OP_RELU     = 3,   // ReLU activation
    OP_DROPOUT  = 4,   // Dropout (training only, eval = identity)
    OP_FLATTEN  = 5,   // zero-cost reshape
    OP_FC       = 6,   // Dense / Fully Connected
    OP_SOFTMAX  = 7,   // Softmax
    N_OP_TYPES
} sww_layer_type_t;

/* --- Padding --- */
#define PAD_VALID   0

/* --- Dataset (fixed by LFBE params) --- */
#define NUM_FRAMES        30
#define NUM_MEL_BINS      40
#define INPUT_LEN         (NUM_FRAMES * NUM_MEL_BINS)   // 1200 floats per sample
#define NUM_CLASSES       3

/* --- Model --- */
#define NUM_SWW_LAYERS_MAX  32
#define MAX_LAYER_NAME    32
#define ALIGN             32

/* --- Training hyperparams --- */
#define LEARNING_RATE      0.01f
#define DROPOUT_RATE       0.2f
#define BN_EPSILON         0.001f

/* --- Dual-core switch: 1=双核, 0=单核 --- */
#define ENABLE_DUAL        0

/* --- Debug: layer output mean/std 打印 --- */
#define SWW_DEBUG_OUTPUT_STATS  1

/* --- Debug: 模块内部 verbose log (layer table / memory report 等) ---
 *   0=静默(仅错误), 1=全部详细输出 */
#ifndef SWW_DEBUG_VERBOSE
#define SWW_DEBUG_VERBOSE  0
#endif

#endif /* SWW_CONFIG_H */
