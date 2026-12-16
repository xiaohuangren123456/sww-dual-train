#ifndef SWW_CONFIG_H
#define SWW_CONFIG_H

/* --- Layer 类型 --- */
typedef enum {
    OP_DW       = 0,   // Depthwise Conv1D, valid pad, no bias
    OP_PW       = 1,   // Pointwise Conv1D (1x1), no bias
    OP_BN       = 2,   // BatchNormalization
    OP_RELU     = 3,   // ReLU activation
    OP_DROPOUT  = 4,   // Dropout (training only, eval = identity)
    OP_FC       = 5,   // Dense / Fully Connected
    OP_SOFTMAX  = 6,   // Softmax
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
#define ENABLE_DUAL        1

/* --- 自适应双核门限开关: 1=按层MACs阈值自动回退单核, 0=全卷积层强制双核 --- */
#define SWW_DUAL_ADAPTIVE           1
#define SWW_DW_FWD_DUAL_MIN_MACS    8000
#define SWW_DW_BWD_DUAL_MIN_MACS    3000
#define SWW_PW_FWD_DUAL_MIN_MACS    16384
#define SWW_PW_BWD_DUAL_MIN_MACS    2048

/* --- Debug: layer output mean/std 打印 --- */
#define SWW_DEBUG_OUTPUT_STATS  0

/* --- Debug: 模块内部 verbose log (layer table / memory report 等) ---
 *   0=静默(仅错误), 1=全部详细输出 */
#ifndef SWW_DEBUG_VERBOSE
#define SWW_DEBUG_VERBOSE  0
#endif

#endif /* SWW_CONFIG_H */
