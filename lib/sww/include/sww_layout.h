#ifndef SWW_LAYOUT_H
#define SWW_LAYOUT_H

#include <stddef.h>

/* 约定:
 *   SWW_LAYOUT_BASELINE = 0 → [T, C] 时间优先 (sww_ops.c 使用)
 *   SWW_LAYOUT_OPT      = 1 → [C, T] 通道优先 (sww_ops_opt.c 使用)
 * 用一个编译期宏切换, 不影响 baseline */

#ifndef SWW_USE_OPT_LAYOUT
#define SWW_USE_OPT_LAYOUT 0   /* 0 = baseline [T,C]; 1 = opt [C,T] */
#endif

#if SWW_USE_OPT_LAYOUT
  #define SWW_OP(c) ((c))       /* opt: 通道优先, c = channel offset (stride=T) */
  #define SWW_OP(t) ((t))       /* opt: 时间优先, t = time offset (stride=C... wait 不对) */
#else
  /* baseline: 时间优先 [T, C]
   * input[t, c] = raw[t * C + c] */
#endif

/* ============================================================
 * 工具函数: 把 [T, C] float 数组重排成 [C, T]
 * 就地重排需要额外空间, 这里提供 out-of-place 版本:
 *   out[c * T + t] = in[t * C + c]
 * ============================================================ */
void sww_layout_rearrange_TC_to_CT(
    const float *in_TC,  /* [T, C] 时间优先 */
    float       *out_CT, /* [C, T] 通道优先 */
    int T, int C);

/* 反向: 把 [C, T] 重排成 [T, C] (用于 debug / PC 对比) */
void sww_layout_rearrange_CT_to_TC(
    const float *in_CT,
    float       *out_TC,
    int T, int C);

/* DW weight 本来就是 [C, K] 通道优先, 不需要重排.
 * BN weight [C] 不需要重排.
 * PW weight [Co, Ci] (output channel first) 等价于通道优先, 不需要重排.
 * 只有 INPUT SAMPLE 需要从 [T=30, C=40] 重排成 [C=40, T=30]. */

#endif /* SWW_LAYOUT_H */
