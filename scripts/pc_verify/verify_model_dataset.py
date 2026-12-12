#!/usr/bin/env python
"""
verify_model_dataset.py — PC 端验证脚本 (对齐 ESP32 Stage 1 输出)
=================================================================

目的: 验证 ESP32 端从 .rodata memcpy 到 PSRAM 的权重 + 从 Flash mmap 的数据集
     和 PC 端原始 Keras 模型 + 原始 packed bin 数据集完全一致.

用法:
    python verify_model_dataset.py \
        --model trained_models/str_ww_ref_model.h5 \
        --dataset_bin benchmark/training/streaming_wakeword/bin/train_packed.bin

输出格式: 和 ESP32 UART 日志格式完全相同 (逐行 key=value),
         方便 diff: python verify... | sort > pc_side.log
         把 ESP32 的 [MODEL] 和 [DATASET] 行 grep 出来同样 sort, diff 即可.

验证方案: L0 (mean/std/min/max/first8) + L1 (CRC32)
          CRC32 按 float32 原始字节 (小端) 计算, 和 esp_crc32_le 行为一致.
"""

import argparse, os, struct, zlib, sys
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf


# ============================================================
#  权重提取 (和 export_all.py 逐行一致 —— 保证转置逻辑相同)
# ============================================================
def extract_dw(layer):
    w = layer.get_weights()[0].astype(np.float32)   # [K, 1, C, 1]
    C = w.shape[2]; K = w.shape[0]
    w_out = w.squeeze(axis=(1, 3)).T.copy()           # [C, K]
    return w_out, C, K

def extract_pw(layer):
    w = layer.get_weights()[0].astype(np.float32)   # [1, 1, Ci, Co]
    Ci = w.shape[2]; Co = w.shape[3]
    w_out = w.squeeze(axis=(0, 1)).T.copy()           # [Co, Ci]
    return w_out, Ci, Co

def extract_bn(layer):
    gamma, beta, mean, var = [a.astype(np.float32) for a in layer.get_weights()]
    return gamma, beta, mean, var

def extract_fc(layer):
    kernel, bias = [a.astype(np.float32) for a in layer.get_weights()]
    w_out = kernel.T.copy()                           # [Co, Ci]
    return w_out, bias


# ============================================================
#  packed bin 数据集读取 (和 sww_dataset_loader.c 完全一致)
# ============================================================
PACKED_HEADER_SIZE = 24
# header layout (6 × uint32): magic=0x44535444, num_samples, T=30, C=40, num_classes=3, label_offset
MAGIC = 0x44535444

def load_packed_bin(path):
    with open(path, 'rb') as f:
        header_bytes = f.read(PACKED_HEADER_SIZE)
        magic, num_samples, T, C, num_classes, label_offset = struct.unpack('<6I', header_bytes)
    assert magic == MAGIC, f"bad magic: 0x{magic:08X}, expect 0x{MAGIC:08X}"
    total_floats = num_samples * T * C
    with open(path, 'rb') as f:
        f.seek(PACKED_HEADER_SIZE)
        data = np.fromfile(f, dtype=np.float32, count=total_floats)
        f.seek(label_offset)
        labels = np.fromfile(f, dtype=np.uint8, count=num_samples)
    data = data.reshape(num_samples, T, C)
    return data, labels


# ============================================================
#  验证辅助 (和 ESP32 端完全一致的统计)
# ============================================================
def stats(arr):
    """mean, std, min, max — 对齐 ESP32 (先算 mean 再算 var, 除以 N, 不是 N-1)"""
    mean = float(arr.mean())
    var  = float(((arr - mean) ** 2).mean())  # population var, 不是 sample
    std  = float(np.sqrt(var))
    mn   = float(arr.min())
    mx   = float(arr.max())
    return mean, std, mn, mx

def crc32_le(arr):
    """按原始 float32 字节 (小端) 计算 CRC32 — 对齐 esp_crc32_le"""
    # arr.tobytes() 就是小端 (x86 + numpy float32 默认小端)
    return zlib.crc32(arr.tobytes()) & 0xFFFFFFFF

def print_first8(arr):
    arr = np.asarray(arr).ravel()
    k = min(8, len(arr))
    return "first[0..{}]: [{}]".format(
        k - 1,
        ', '.join(f'{v:.8f}' for v in arr[:k]))


# ============================================================
#  主验证
# ============================================================
def verify(model_path, dataset_bin_path, dataset_dump_count=3):
    print("============================================")
    print("  PC-Side Model + Dataset Verification")
    print("  (对齐 ESP32 Stage 1 UART 日志)")
    print("============================================")

    # --- 1. 加载 Keras 模型 ---
    print(f"\n加载模型: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)

    dw_blocks, pw_blocks, bn_blocks = [], [], []
    fc = None
    for layer in model.layers:
        cls = layer.__class__.__name__
        if cls == 'InputLayer' or 'input' in layer.name.lower():
            continue
        if cls == 'DepthwiseConv2D':
            w, C, K = extract_dw(layer)
            dw_blocks.append({'w': w, 'C': C, 'K': K})
        elif cls == 'Conv2D':
            w, Ci, Co = extract_pw(layer)
            pw_blocks.append({'w': w, 'Ci': Ci, 'Co': Co})
        elif cls == 'BatchNormalization':
            g, bt, m, v = extract_bn(layer)
            bn_blocks.append({'gamma': g, 'beta': bt, 'mean': m, 'var': v, 'C': g.shape[0]})
        elif cls == 'Dense':
            w, bias = extract_fc(layer)
            fc = {'w': w, 'bias': bias, 'Ci': w.shape[1], 'Co': w.shape[0]}

    # --- 2. 逐权重 tensor dump ---
    print("\n========== MODEL WEIGHTS VERIFICATION ==========")
    total_floats = 0

    for i, dw in enumerate(dw_blocks):
        arr = dw['w']
        mean, std, mn, mx = stats(arr)
        crc = crc32_le(arr)
        n = arr.size
        C, K = arr.shape
        total_floats += n
        line = (f"MODEL layer=DW{i:<6} tensor=weight shape=[{C},{K}] n={n}  "
                f"mean={mean: .8f} std={std: .8f} min={mn: .8f} max={mx: .8f} crc32=0x{crc:08X}")
        print(f"  {line}")
        if n <= 64:
            print(f"  {print_first8(arr)}")

    for i, pw in enumerate(pw_blocks):
        arr = pw['w']
        mean, std, mn, mx = stats(arr)
        crc = crc32_le(arr)
        n = arr.size
        Co, Ci = arr.shape
        total_floats += n
        line = (f"MODEL layer=PW{i:<6} tensor=weight shape=[{Co},{Ci}] n={n}  "
                f"mean={mean: .8f} std={std: .8f} min={mn: .8f} max={mx: .8f} crc32=0x{crc:08X}")
        print(f"  {line}")
        if n <= 64:
            print(f"  {print_first8(arr)}")
        # PW Keras Conv2D use_bias=False — ESP32 端 bias=NULL 也不打印, 这里跳过

    for i, bn in enumerate(bn_blocks):
        C = bn['C']
        for pname, pkey in [('gamma', 'gamma'), ('beta', 'beta'),
                            ('rmean', 'mean'), ('rvar', 'var')]:
            arr = bn[pkey]
            mean, std, mn, mx = stats(arr)
            crc = crc32_le(arr)
            total_floats += C
            line = (f"MODEL layer=BN{i:<6} tensor={pname:<5} shape=[{C}]       n={C}  "
                    f"mean={mean: .8f} std={std: .8f} min={mn: .8f} max={mx: .8f} crc32=0x{crc:08X}")
            print(f"  {line}")
            print(f"  {print_first8(arr)}")

    # FC weight + bias
    arr = fc['w']
    mean, std, mn, mx = stats(arr)
    crc = crc32_le(arr)
    n = arr.size
    Co, Ci = arr.shape
    total_floats += n
    line = (f"MODEL layer=FC       tensor=weight shape=[{Co},{Ci}] n={n}  "
            f"mean={mean: .8f} std={std: .8f} min={mn: .8f} max={mx: .8f} crc32=0x{crc:08X}")
    print(f"  {line}")
    if n <= 64:
        print(f"  {print_first8(arr)}")
    arr = fc['bias']
    mean, std, mn, mx = stats(arr)
    crc = crc32_le(arr)
    total_floats += arr.size
    line = (f"MODEL layer=FC       tensor=bias  shape=[{Co}]       n={Co}  "
            f"mean={mean: .8f} std={std: .8f} min={mn: .8f} max={mx: .8f} crc32=0x{crc:08X}")
    print(f"  {line}")
    print(f"  {print_first8(arr)}")

    print(f"  total_weight_floats={total_floats}  total_bytes={total_floats*4}")
    print("========== MODEL WEIGHTS END ==========")

    # --- 3. 数据集 ---
    print(f"\n加载数据集: {dataset_bin_path}")
    data, labels = load_packed_bin(dataset_bin_path)
    num_samples, T, C = data.shape
    print(f"  num_samples={num_samples}  shape_per_sample=[{T},{C}]  features={T*C}")

    print("\n========== DATASET VERIFICATION ==========")
    N = min(dataset_dump_count, num_samples)
    for s in range(N):
        x = data[s].astype(np.float32).ravel()  # 对齐 ESP32 连续访问
        y = int(labels[s])
        mean, std, mn, mx = stats(x)
        crc = crc32_le(x)
        line = (f"DATASET sample={s} label={y}  shape=[{T},{C}]  "
                f"mean={mean: .8f} std={std: .8f} min={mn: .8f} max={mx: .8f} crc32=0x{crc:08X}")
        print(f"  {line}")
        print(f"  {print_first8(x)}")
    print("========== DATASET END ==========")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model',      required=True, help='Keras .h5 model path')
    p.add_argument('--dataset_bin', required=True, help='packed train_packed.bin path')
    p.add_argument('--dataset_dump_count', type=int, default=3)
    args = p.parse_args()
    verify(args.model, args.dataset_bin, args.dataset_dump_count)


if __name__ == '__main__':
    main()
