#ifndef VWW_MODEL_H
#define VWW_MODEL_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "esp_err.h"
#include "nn_config.h"

typedef enum { K_CONV = 0, K_DW = 1, K_PW = 2 } vww_kind_t;

/* Conv (with bias) -> BatchNorm (frozen running stats) -> ReLU.
 * Tensors are channel-first [C, H*W]; TF "same" padding. */
typedef struct {
    vww_kind_t kind;
    int ci, co, k, stride;
    int in_h, in_w, out_h, out_w, pad_t, pad_l;
    float *w, *b, *gamma, *beta;          /* params */
    float *dw, *db, *dgamma, *dbeta;      /* grads  */
    float *rmean, *rvar, *invstd;         /* frozen BN stats */
    float *cal_q;                         /* calibration accumulator of E[z^2] */
    float *z, *a;                         /* saved pre-BN output and ReLU output [co, out_h*out_w] */
} vww_layer_t;

typedef struct {
    uint64_t conv_us[VWW_NUM_CONV + 1];   /* last slot = pool + FC */
    uint64_t conv_c0[VWW_NUM_CONV + 1];
    uint64_t conv_c1[VWW_NUM_CONV + 1];
    uint64_t ew_us[VWW_NUM_CONV + 1];
    uint64_t total_us;
} vww_prof_t;

extern vww_layer_t g_vww[VWW_NUM_CONV];

esp_err_t vww_model_init(void);
void      vww_model_deinit(void);
void      vww_model_reset(uint32_t seed);    /* He-normal weights, BN identity, Adam cleared */

size_t    vww_num_params(void);
float    *vww_params(void);
float    *vww_grads(void);
float    *vww_fc_w(void);
float    *vww_fc_dw(void);

size_t    vww_num_bn(void);                  /* total BN channels over all conv layers */
/* Loads frozen BN statistics, concatenated per layer in layer order */
void      vww_set_bn(const float *mean, const float *var);
void      vww_adam_reset(void);
void      vww_set_lr(float lr);

/* Sets BN running mean/var of every layer from the pooled statistics of n consecutive images */
void      vww_calibrate_bn(const float *imgs, int n);

/* img is [3, 96*96]. Returns cross-entropy loss; logits[2] written if non-NULL */
float     vww_forward(const float *img, int label, float *logits, vww_prof_t *prof);
void      vww_backward(const float *img, vww_prof_t *prof);
uint64_t  vww_adam_step(void);

#endif /* VWW_MODEL_H */
