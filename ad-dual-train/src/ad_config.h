#ifndef AD_CONFIG_H
#define AD_CONFIG_H

/* MLPerf Tiny anomaly detection (DCASE2020 ToyCar) Dense AutoEncoder:
 * 640 -> 128 -> 128 -> 128 -> 128 -> 8 -> 128 -> 128 -> 128 -> 128 -> 640
 * Every Dense except the last is followed by BatchNorm + ReLU. */
#define AD_N_MELS          128
#define AD_FRAMES          5
#define AD_INPUT_DIM       (AD_N_MELS * AD_FRAMES)   /* 640 */
#define AD_NUM_DENSE       10

/* Largest batch the buffers are sized for (vectors per step) */
#define AD_MAX_BATCH       128

/* Keras defaults used by the reference model */
#define AD_BN_EPS          1e-3f
#define AD_BN_MOMENTUM     0.99f
#define AD_LR              1e-3f
#define AD_ADAM_B1         0.9f
#define AD_ADAM_B2         0.999f
#define AD_ADAM_EPS        1e-7f

/* Adaptive dual-core MACs threshold (same values as sww-dual-train) */
#define AD_DUAL_ADAPTIVE         1
#define AD_FWD_DUAL_MIN_MACS     16384
#define AD_BWD_DUAL_MIN_MACS     2048

/* Benchmark plan */
#define AD_BENCH_EPOCHS          2
#define AD_BENCH_BATCHES         8      /* batches per epoch */
#define AD_SEED                  20261219u

/* Finite-difference gradient check before benchmarking */
#define AD_GRAD_CHECK            1

#endif /* AD_CONFIG_H */
