#include "sww_layout.h"
#include <string.h>

void sww_layout_rearrange_TC_to_CT(
    const float *in_TC, float *out_CT, int T, int C)
{
    /* out[c, t] = in[t, c] */
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < C; c++) {
            out_CT[c * T + t] = in_TC[t * C + c];
        }
    }
}

void sww_layout_rearrange_CT_to_TC(
    const float *in_CT, float *out_TC, int T, int C)
{
    /* out[t, c] = in[c, t] */
    for (int c = 0; c < C; c++) {
        for (int t = 0; t < T; t++) {
            out_TC[t * C + c] = in_CT[c * T + t];
        }
    }
}

/* 批量重排: 把一整个 packed bin dataset 里的所有样本 [num_samples, T, C]
 * 重排成 [num_samples, C, T].
 * out 空间由调用者分配, 和 in 大小相同 (num_samples * T * C * sizeof(float)). */
void sww_layout_rearrange_dataset(
    const float *in_TC, float *out_CT,
    int num_samples, int T, int C)
{
    size_t sample_floats = (size_t)T * C;
    size_t sample_bytes = sample_floats * sizeof(float);
    for (int s = 0; s < num_samples; s++) {
        const float *src = in_TC + s * sample_floats;
        float       *dst = out_CT + s * sample_floats;
        sww_layout_rearrange_TC_to_CT(src, dst, T, C);
    }
}
