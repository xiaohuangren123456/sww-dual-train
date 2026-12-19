#ifndef AD_MODEL_H
#define AD_MODEL_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "esp_err.h"
#include "ad_config.h"

typedef struct {
    int    ci, co;
    bool   has_bn;
    float *w, *b, *gamma, *beta;          /* views into params */
    float *dw, *db, *dgamma, *dbeta;      /* views into grads  */
    float *rmean, *rvar, *invstd;         /* BN running stats + batch invstd */
} ad_layer_t;

typedef struct {
    uint64_t gemm_us[AD_NUM_DENSE];
    uint64_t gemm_c0[AD_NUM_DENSE];
    uint64_t gemm_c1[AD_NUM_DENSE];
    uint64_t ew_us[AD_NUM_DENSE];         /* bias + BN + ReLU */
    uint64_t total_us;
} ad_fwd_prof_t;

typedef struct {
    uint64_t ew_us[AD_NUM_DENSE];         /* ReLU' + BN' + dbias */
    uint64_t dw_us[AD_NUM_DENSE];
    uint64_t dw_c0[AD_NUM_DENSE];
    uint64_t dw_c1[AD_NUM_DENSE];
    uint64_t dx_us[AD_NUM_DENSE];
    uint64_t dx_c0[AD_NUM_DENSE];
    uint64_t dx_c1[AD_NUM_DENSE];
    uint64_t total_us;
} ad_bwd_prof_t;

extern ad_layer_t g_ad_layers[AD_NUM_DENSE];

esp_err_t ad_model_init(void);
void      ad_model_deinit(void);

/* Glorot-uniform weights, zero bias, gamma=1, beta=0, fresh running stats and Adam state */
void      ad_model_reset(uint32_t seed);

size_t    ad_num_params(void);
float    *ad_params(void);
float    *ad_grads(void);

/* X is [640, B] feature-major. Returns MSE reconstruction loss.
 * training=true uses batch statistics in BN and updates running stats. */
float     ad_forward(const float *X, int B, bool training, ad_fwd_prof_t *prof);

/* Gradients of the last ad_forward(training=true) call into ad_grads() */
void      ad_backward(const float *X, int B, ad_bwd_prof_t *prof);

/* Returns elapsed microseconds */
uint64_t  ad_adam_step(void);

#endif /* AD_MODEL_H */
