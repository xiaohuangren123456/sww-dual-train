#ifndef NN_DUAL_H
#define NN_DUAL_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

/* Runtime switch: false = run everything on the calling core only */
extern bool g_nn_use_dual;

esp_err_t nn_dual_init(void);
void      nn_dual_deinit(void);
bool      nn_dual_has_dsp(void);

/* fn(ctx, core, start, end) processes [start, end); core selects per-core scratch */
typedef void (*nn_range_fn_t)(void *ctx, int core, int start, int end);

/* Runs fn over [0, n). With dual enabled the range is split into two halves whose
 * boundary is a multiple of `align`; c0/c1 receive per-core compute time (0 if single). */
void nn_parallel_for(nn_range_fn_t fn, void *ctx, int n, int align, bool allow_dual,
                     uint64_t *c0_us, uint64_t *c1_us);

/* ---- GEMMs (nn_gemm.c). All tensors feature-major [C, B]; Dense weight is [Co, Ci]. ---- */

/* true = SRAM-tiled esp-dsp GEMM, false = kernels ported verbatim from sww-dual-train */
extern bool g_nn_gemm_tiled;

esp_err_t nn_gemm_init(void);
void      nn_gemm_deinit(void);

/* Y[Co,B] = W[Co,Ci] * X[Ci,B] */
void nn_gemm_fwd(const float *X, const float *W, float *Y,
                 int Ci, int Co, int B, uint64_t *c0_us, uint64_t *c1_us);

/* dW[Co,Ci] = dY[Co,B] * X[Ci,B]^T */
void nn_gemm_bwd_w(const float *X, const float *dY, float *dW,
                   int Ci, int Co, int B, uint64_t *c0_us, uint64_t *c1_us);

/* dX[Ci,B] = W^T * dY (dX is overwritten) */
void nn_gemm_bwd_x(const float *dY, const float *W, float *dX,
                   int Ci, int Co, int B, uint64_t *c0_us, uint64_t *c1_us);

#endif /* NN_DUAL_H */
