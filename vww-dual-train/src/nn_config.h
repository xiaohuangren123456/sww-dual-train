#ifndef NN_CONFIG_H
#define NN_CONFIG_H

/* MLPerf Tiny Visual Wake Words reference: MobileNetV1 alpha=0.25, 96x96x3 -> 2 classes */
#define VWW_IN_H        96
#define VWW_IN_W        96
#define VWW_IN_C        3
#define VWW_CLASSES     2
#define VWW_NUM_CONV    27      /* conv1 + 13 x (depthwise 3x3 + pointwise 1x1) */

#define NN_BN_EPS       1e-3f
#define NN_LR           1e-3f
#define NN_ADAM_B1      0.9f
#define NN_ADAM_B2      0.999f
#define NN_ADAM_EPS     1e-7f

/* Adaptive dual-core MACs threshold (same values as sww-dual-train) */
#define NN_DUAL_ADAPTIVE         1
#define NN_FWD_DUAL_MIN_MACS     16384
#define NN_BWD_DUAL_MIN_MACS     2048

/* Fine-tuning plan: batch size 1 (one Adam update per image), frozen pretrained BN */
#define NN_FT_LR                 5e-5f
#define NN_FT_EPOCHS             3
#define NN_FT_HFLIP              1      /* random horizontal flip, as in train_vww.py */
#define NN_BENCH_STEPS           16     /* single vs dual timing / equality run */
#define NN_SEED                  20261219u

#define NN_GRAD_CHECK            1

#endif /* NN_CONFIG_H */
