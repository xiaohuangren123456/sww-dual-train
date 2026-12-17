#ifndef SWW_LAYOUT_H
#define SWW_LAYOUT_H

#include <stddef.h>

/* Rearrange input tensor from [T, C] to channel-first [C, T] */
void sww_layout_rearrange_TC_to_CT(const float *in_TC, float *out_CT, int T, int C);

/* Rearrange tensor from [C, T] back to [T, C] */
void sww_layout_rearrange_CT_to_TC(const float *in_CT, float *out_TC, int T, int C);

#endif /* SWW_LAYOUT_H */
