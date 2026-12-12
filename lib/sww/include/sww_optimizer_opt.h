#ifndef SWW_OPTIMIZER_OPT_H
#define SWW_OPTIMIZER_OPT_H

#include <stddef.h>
#include "sww_optimizer.h"   /* 复用签名 */

/* opt 版: 内部用 esp-dsp 向量化. 外部签名同 sww_optimizer_sgd_step */
void sww_optimizer_opt_sgd_step(
    float       *weights,
    const float *grads,
    size_t       N,
    float        lr);

/* opt 版 grads_zero: 用 memset 最快, 和 baseline 一样 */
void sww_optimizer_opt_grads_zero(float *grads, size_t N);

#endif
