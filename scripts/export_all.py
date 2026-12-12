#!/usr/bin/env python
"""
一键导出 MLPerf Tiny Streaming Wakeword 模型到 ESP32 可用格式。

输入: .h5 Keras 模型文件
输出: esp32_headers/sww_weights.h  +  esp32_headers/sww_model.h

用法:
    python export_all.py --model trained_models/str_ww_ref_model.h5 --output_dir ./esp32_headers

产出结构 (两个文件):
    sww_model.h    ← #define 所有层的 shape / kernel / 通道数 / 长度 / epsilon
    sww_weights.h  ← const float dw0_w[40*3] = {...}; 等所有权重数组

ESP32 端用法:
    #include "sww_model.h"
    #include "sww_weights.h"
    // 调 dw_conv1d_forward(input, act0, dw0_w, DW0_IN_LEN, DW0_C, DW0_K, DW0_STRIDE, DW0_PAD);
"""

import argparse, os, re, json
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf


# ================================================================
#  从 Keras 层提取权重 + 做转置/reshape
# ================================================================

def extract_dw(layer):
    w = layer.get_weights()[0].astype(np.float32)   # [kernel_h, 1, C, 1]
    # 目标: [C, kernel_h] (每个通道一行)
    C = w.shape[2]; K = w.shape[0]
    w_out = w.squeeze(axis=(1,3)).T.copy()           # [C, K]
    return w_out, C, K

def extract_pw(layer):
    w = layer.get_weights()[0].astype(np.float32)   # [1, 1, Ci, Co]
    # 目标: [Co, Ci] (每个输出通道一行)
    Ci = w.shape[2]; Co = w.shape[3]
    w_out = w.squeeze(axis=(0,1)).T.copy()           # [Co, Ci]
    return w_out, Ci, Co

def extract_bn(layer):
    gamma, beta, mean, var = [a.astype(np.float32) for a in layer.get_weights()]
    return gamma, beta, mean, var

def extract_dense(layer):
    kernel, bias = [a.astype(np.float32) for a in layer.get_weights()]
    # kernel Keras shape [in, out]; 目标 [out, in]
    w_out = kernel.T.copy()
    return w_out, bias


# ================================================================
#  C 数组序列化
# ================================================================

def _arr2c(arr_name, arr, indent=4):
    """把 numpy array 转成 C const 数组定义字符串 (无损: repr(float32))."""
    flat = arr.flatten().astype(np.float32)
    lines = [f"const float {arr_name}[{len(flat)}] = {{"]
    step = 8
    for i in range(0, len(flat), step):
        # repr(np.float32) 是 Python 保证的无损格式化, 和 C float32 完全 round-trip
        chunk = ', '.join(f'{np.float32(v)!r}f' for v in flat[i:i+step])
        comma = ',' if i + step < len(flat) else ''
        lines.append(f"{' ' * indent}{chunk}{comma}")
    lines.append("};")
    return '\n'.join(lines)


# ================================================================
#  主导出函数
# ================================================================

def export(model_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    print(f"加载模型: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    dw_blocks = []   # [(w_out, C, K)] × 4
    pw_blocks = []   # [(w_out, Ci, Co)] × 4
    bn_blocks = []   # [(gamma, beta, mean, var, C)] × 4
    fc = None        # (w_out, bias)

    # 遍历层, 收集权重
    print("\n层遍历:")
    for layer in model.layers:
        cls = layer.__class__.__name__
        if cls == 'InputLayer' or 'input' in layer.name.lower():
            continue

        if cls == 'DepthwiseConv2D':
            w, C, K = extract_dw(layer)
            dw_blocks.append({'w': w, 'C': C, 'K': K, 'name': layer.name})
            print(f"  DW:   {layer.name}  C={C}  K={K}  → shape {w.shape}")

        elif cls == 'Conv2D':
            w, Ci, Co = extract_pw(layer)
            pw_blocks.append({'w': w, 'Ci': Ci, 'Co': Co, 'name': layer.name})
            print(f"  PW:   {layer.name}  Ci={Ci}  Co={Co}  → shape {w.shape}")

        elif cls == 'BatchNormalization':
            gamma, beta, mean, var = extract_bn(layer)
            bn_blocks.append({
                'gamma': gamma, 'beta': beta, 'mean': mean, 'var': var,
                'C': gamma.shape[0], 'name': layer.name
            })
            print(f"  BN:   {layer.name}  C={gamma.shape[0]}")

        elif cls == 'Dense':
            w, bias = extract_dense(layer)
            fc = {'w': w, 'bias': bias, 'In': w.shape[1], 'Out': w.shape[0]}
            print(f"  FC:   {layer.name}  In={w.shape[1]}  Out={w.shape[0]}  → w={w.shape}, b={bias.shape}")

    assert len(dw_blocks) == 4, f"期望 4 个 DW, 实际 {len(dw_blocks)}"
    assert len(pw_blocks) == 4, f"期望 4 个 PW, 实际 {len(pw_blocks)}"
    assert len(bn_blocks) == 4, f"期望 4 个 BN, 实际 {len(bn_blocks)}"
    assert fc is not None,     "期望 1 个 Dense"

    # ================================================================
    #  计算每层 shape 和长度 (valid padding: out_len = in_len - K + 1)
    # ================================================================
    in_len = 30
    frame0_C = 40   # LFBE mel bins

    # DW0: in_len=30 → out_len = 30 - K0 + 1
    dw0_out_len = in_len - dw_blocks[0]['K'] + 1  # 28
    dw0_C       = dw_blocks[0]['C']                 # 40
    pw0_Co      = pw_blocks[0]['Co']                # 128

    # DW1: in_len = pw0_out_len = dw0_out_len (PW 1×1 不改变长度)
    pw0_out_len = dw0_out_len                        # 28
    dw1_out_len = pw0_out_len - dw_blocks[1]['K'] + 1  # 24
    dw1_C       = dw_blocks[1]['C']                 # 128
    pw1_Co      = pw_blocks[1]['Co']                # 128

    pw1_out_len = dw1_out_len                        # 24
    dw2_out_len = pw1_out_len - dw_blocks[2]['K'] + 1  # 15
    dw2_C       = dw_blocks[2]['C']
    pw2_Co      = pw_blocks[2]['Co']

    pw2_out_len = dw2_out_len                        # 15
    dw3_out_len = pw2_out_len - dw_blocks[3]['K'] + 1  # 1
    dw3_C       = dw_blocks[3]['C']
    pw3_Co      = pw_blocks[3]['Co']

    pw3_out_len = dw3_out_len                        # 1

    fc_In  = fc['In']   # 32
    fc_Out = fc['Out']  # 3

    # BN epsilon (keras 里默认 1e-3, 但我们需要从层里拿)
    bn_eps = bn_blocks[0]['name'] and getattr(model.get_layer(bn_blocks[0]['name']), 'epsilon', 1e-3) or 1e-3

    # ================================================================
    #  写 sww_model.h
    # ================================================================
    model_h_path = os.path.join(out_dir, 'sww_model.h')
    with open(model_h_path, 'w', encoding='utf-8') as f:
        f.write("// Auto-generated by export_all.py — DO NOT EDIT\n\n")
        f.write("#pragma once\n\n")
        f.write("// === 模型基础配置 ===\n")
        f.write(f"#define SAMPLE_RATE        16000\n")
        f.write(f"#define WINDOW_SIZE        1024\n")
        f.write(f"#define WINDOW_STRIDE      512\n")
        f.write(f"#define NUM_MEL_BINS       40\n")
        f.write(f"#define NUM_FRAMES         30\n")
        f.write(f"#define INPUT_LEN          (NUM_FRAMES * NUM_MEL_BINS)  // 1200 floats\n")
        f.write(f"#define NUM_CLASSES        3\n\n")
        f.write("// === 类别名称 ===\n")
        f.write("// 0: Marvin  1: Silence  2: Unknown\n\n")

        f.write("// === DW Block 0 ===\n")
        f.write(f"#define DW0_IN_LEN         {in_len}\n")
        f.write(f"#define DW0_OUT_LEN        {dw0_out_len}   // valid padding: {in_len} - {dw_blocks[0]['K']} + 1\n")
        f.write(f"#define DW0_C              {dw0_C}\n")
        f.write(f"#define DW0_K              {dw_blocks[0]['K']}\n")
        f.write(f"#define DW0_STRIDE         1\n")
        f.write(f"#define DW0_PAD            0   // valid\n\n")

        f.write("// === PW Block 0 ===\n")
        f.write(f"#define PW0_OUT_LEN        {pw0_out_len}   // 1×1 conv 不改变长度\n")
        f.write(f"#define PW0_Ci             {dw0_C}\n")
        f.write(f"#define PW0_Co             {pw0_Co}\n\n")

        f.write("// === BN Block 0 ===\n")
        f.write(f"#define BN0_LEN            {pw0_out_len}\n")
        f.write(f"#define BN0_C              {pw0_Co}\n\n")

        f.write("// === DW Block 1 ===\n")
        f.write(f"#define DW1_IN_LEN         {pw0_out_len}\n")
        f.write(f"#define DW1_OUT_LEN        {dw1_out_len}\n")
        f.write(f"#define DW1_C              {dw1_C}\n")
        f.write(f"#define DW1_K              {dw_blocks[1]['K']}\n\n")

        f.write("// === PW Block 1 ===\n")
        f.write(f"#define PW1_OUT_LEN        {pw1_out_len}\n")
        f.write(f"#define PW1_Ci             {dw1_C}\n")
        f.write(f"#define PW1_Co             {pw1_Co}\n\n")

        f.write("// === BN Block 1 ===\n")
        f.write(f"#define BN1_LEN            {pw1_out_len}\n")
        f.write(f"#define BN1_C              {pw1_Co}\n\n")

        f.write("// === DW Block 2 ===\n")
        f.write(f"#define DW2_IN_LEN         {pw1_out_len}\n")
        f.write(f"#define DW2_OUT_LEN        {dw2_out_len}\n")
        f.write(f"#define DW2_C              {dw2_C}\n")
        f.write(f"#define DW2_K              {dw_blocks[2]['K']}\n\n")

        f.write("// === PW Block 2 ===\n")
        f.write(f"#define PW2_OUT_LEN        {pw2_out_len}\n")
        f.write(f"#define PW2_Ci             {dw2_C}\n")
        f.write(f"#define PW2_Co             {pw2_Co}\n\n")

        f.write("// === BN Block 2 ===\n")
        f.write(f"#define BN2_LEN            {pw2_out_len}\n")
        f.write(f"#define BN2_C              {pw2_Co}\n\n")

        f.write("// === DW Block 3 ===\n")
        f.write(f"#define DW3_IN_LEN         {pw2_out_len}\n")
        f.write(f"#define DW3_OUT_LEN        {dw3_out_len}\n")
        f.write(f"#define DW3_C              {dw3_C}\n")
        f.write(f"#define DW3_K              {dw_blocks[3]['K']}\n\n")

        f.write("// === PW Block 3 ===\n")
        f.write(f"#define PW3_OUT_LEN        {pw3_out_len}\n")
        f.write(f"#define PW3_Ci             {dw3_C}\n")
        f.write(f"#define PW3_Co             {pw3_Co}\n\n")

        f.write("// === BN Block 3 ===\n")
        f.write(f"#define BN3_LEN            {pw3_out_len}\n")
        f.write(f"#define BN3_C              {pw3_Co}\n\n")

        f.write("// === Dense ===\n")
        f.write(f"#define FC_IN               {fc_In}\n")
        f.write(f"#define FC_OUT              {fc_Out}\n\n")

        f.write("// === BN epsilon ===\n")
        f.write(f"#define BN_EPSILON          {bn_eps}f\n\n")

        # 内存估算 (float32, 激活只算峰值)
        f.write("// === 激活 buffer 大小估算 ===\n")
        f.write(f"// peak activation ≈ DW2_OUT_LEN * PW2_Co = {dw2_out_len * pw2_Co} floats = "
                f"{dw2_out_len * pw2_Co * 4} bytes\n")

    # ================================================================
    #  写 sww_weights.h
    # ================================================================
    w_h_path = os.path.join(out_dir, 'sww_weights.h')
    with open(w_h_path, 'w', encoding='utf-8') as f:
        f.write("// Auto-generated by export_all.py — DO NOT EDIT\n")
        f.write("// All weights are float32, row-major\n")
        f.write("// DW weights: [C][K] — dw_w[c*K + k]\n")
        f.write("// PW weights: [Co][Ci] — pw_w[oc*Ci + ic]\n")
        f.write("// Dense weight: [Out][In] — fc_w[out_ch*In + i]\n")
        f.write("// BN params: per-channel arrays, index by channel c\n\n")
        f.write("#pragma once\n\n")

        total_bytes = 0

        # --- DW ---
        for i, dw in enumerate(dw_blocks):
            name = f"dw{i}_w"
            C = dw['C']; K = dw['K']
            f.write(f"// DW Block {i}: C={C}, K={K}, shape [{C}][{K}]\n")
            f.write(_arr2c(name, dw['w']))
            f.write(f"   // 用途: dw_conv1d_forward(in, out, {name}, DW{i}_IN_LEN, DW{i}_C, DW{i}_K, DW{i}_STRIDE, DW{i}_PAD)\n")
            f.write(f"   // out[t*C + c] = sum_k(in[(t+k)*C + c] * {name}[c*K + k])\n\n")
            total_bytes += dw['w'].nbytes

        # --- PW ---
        for i, pw in enumerate(pw_blocks):
            name = f"pw{i}_w"
            Ci = pw['Ci']; Co = pw['Co']
            f.write(f"// PW Block {i}: Ci={Ci}, Co={Co}, shape [{Co}][{Ci}]\n")
            f.write(_arr2c(name, pw['w']))
            f.write(f"   // 用途: pw_conv1d_forward(in, out, {name}, PW{i}_OUT_LEN, PW{i}_Ci, PW{i}_OUT_LEN, PW{i}_Co)\n")
            f.write(f"   // out[t*Co + oc] = sum_ic(in[t*Ci + ic] * {name}[oc*Ci + ic])\n\n")
            total_bytes += pw['w'].nbytes

        # --- BN ---
        for i, bn in enumerate(bn_blocks):
            C = bn['C']
            for pname, pkey in [('gamma', 'gamma'), ('beta', 'beta'),
                                ('mean', 'mean'), ('var', 'var')]:
                arr_name = f"bn{i}_{pname}"
                f.write(f"// BN Block {i} {pname}: C={C}\n")
                f.write(_arr2c(arr_name, bn[pkey]))
                f.write("\n")
                total_bytes += bn[pkey].nbytes
            f.write("// BN forward: x_hat = (x - mean) / sqrt(var + eps);  y = gamma * x_hat + beta\n\n")

        # --- FC ---
        f.write(f"// Dense: In={fc['In']}, Out={fc['Out']}\n")
        f.write(_arr2c("fc_w", fc['w']))
        f.write(f"   // shape [{fc['Out']}][{fc['In']}], row-major: fc_w[out_ch*{fc['In']} + i]\n\n")
        f.write(_arr2c("fc_b", fc['bias']))
        f.write("   // fc_b[out_ch]\n\n")
        total_bytes += fc['w'].nbytes + fc['bias'].nbytes

    # 统计
    total_params = total_bytes // 4
    print(f"\n完成!")
    print(f"  sww_model.h   → {model_h_path}")
    print(f"  sww_weights.h → {w_h_path}")
    print(f"  总权重: {total_params:,} 个 float32 参数, {total_bytes/1024:.1f} KB")

    # 打印每层统计
    print("\n  每层统计:")
    print(f"  {'层':<20} {'shape':<16} {'params':>8}  {'KB':>7}")
    print(f"  {'-'*55}")
    for i, dw in enumerate(dw_blocks):
        n = dw['w'].size
        print(f"  DW{i}                [{dw['C']}][{dw['K']}]    {n:>8}  {n*4/1024:>7.2f}")
    for i, pw in enumerate(pw_blocks):
        n = pw['w'].size
        print(f"  PW{i}                [{pw['Co']}][{pw['Ci']}]   {n:>8}  {n*4/1024:>7.2f}")
    for i, bn in enumerate(bn_blocks):
        n = sum(p.size for p in [bn['gamma'], bn['beta'], bn['mean'], bn['var']])
        print(f"  BN{i} (4 params)     [{bn['C']}] × 4         {n:>8}  {n*4/1024:>7.2f}")
    print(f"  FC                   [{fc['Out']}][{fc['In']}]  {fc['w'].size + fc['bias'].size:>8}  {(fc['w'].size+fc['bias'].size)*4/1024:>7.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model',     required=True, help='.h5 文件路径')
    p.add_argument('--output_dir', default='./esp32_headers')
    args = p.parse_args()
    export(args.model, args.output_dir)


if __name__ == '__main__':
    main()
