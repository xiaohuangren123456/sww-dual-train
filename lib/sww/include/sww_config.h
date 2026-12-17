#ifndef SWW_CONFIG_H
#define SWW_CONFIG_H

/* Layer types */
typedef enum {
    OP_DW       = 0,   // Depthwise Conv1D, valid pad, no bias
    OP_PW       = 1,   // Pointwise Conv1D (1x1), no bias
    OP_BN       = 2,   // BatchNormalization
    OP_RELU     = 3,   // ReLU activation
    OP_FC       = 4,   // Dense / Fully Connected
    OP_SOFTMAX  = 5,   // Softmax
    N_OP_TYPES
} sww_layer_type_t;

/* Padding */
#define PAD_VALID   0

/* Dataset dimensions (LFBE features) */
#define NUM_FRAMES        30
#define NUM_MEL_BINS      40
#define INPUT_LEN         (NUM_FRAMES * NUM_MEL_BINS)   // 1200 floats per sample
#define NUM_CLASSES       3

/* Model capacity limits */
#define NUM_SWW_LAYERS_MAX  32
#define MAX_LAYER_NAME    32
#define ALIGN             32

/* Default training hyperparameters */
#define LEARNING_RATE      0.01f
#define BN_EPSILON         0.001f

/* Dual-core execution switch (1=dual, 0=single) */
#define ENABLE_DUAL        1

/* Random initialization switch (1=Glorot Uniform from scratch, 0=pretrained) */
#define SWW_RAND_INIT      0
#define SWW_RAND_INIT_SEED 20261217u

/* Adaptive dual-core MACs threshold switch (1=fallback to single core below threshold, 0=always dual) */
#define SWW_DUAL_ADAPTIVE           1
#define SWW_DW_FWD_DUAL_MIN_MACS    8000
#define SWW_DW_BWD_DUAL_MIN_MACS    3000
#define SWW_PW_FWD_DUAL_MIN_MACS    16384
#define SWW_PW_BWD_DUAL_MIN_MACS    2048

/* SRAM staging benchmark (1=stage weights/activations/grads in internal SRAM per layer, no update; 0=PSRAM baseline) */
#define SWW_SRAM_STAGE              0

/* Energy measurement branch for PPK2 (1=disable logs/timers, GPIO trigger + idle baseline; 0=normal) */
#define SWW_ENERGY_EXP              0
#define SWW_ENERGY_TRIGGER_GPIO     4

/* Print per-layer output mean/std during forward (1=enable, 0=disable) */
#define SWW_DEBUG_OUTPUT_STATS  0

/* Module-internal verbose logging (1=enable, 0=errors only) */
#ifndef SWW_DEBUG_VERBOSE
#define SWW_DEBUG_VERBOSE  0
#endif

#endif /* SWW_CONFIG_H */
