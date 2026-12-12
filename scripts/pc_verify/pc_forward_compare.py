#!/usr/bin/env python
"""
PC 端逐层 forward dump — 和 ESP32-S3 纯 C 实现逐层对照
=====================================================
方案: 直接复用原始 Keras 模型的所有层中间输出, 最后手动拆
Dense(softmax) → FC(raw scores) + Softmax(logits).

层号映射 (Keras → 我们的 22 层):
  Keras[0] InputLayer    → skip
  Keras[1] DepthwiseConv2D → our[0] DW0
  Keras[2] Conv2D          → our[1] PW0
  Keras[3] BN              → our[2] BN0
  Keras[4] Activation(ReLU)→ our[3] ReLU0
  Keras[5] Dropout         → our[4] Dropout0  (eval=identity)
  ... (block 1, 2, 3 同上)
  Keras[21] Flatten        → our[20] (不单独 dump, 和 Dropout3 合并)
  Keras[22] Dense(softmax) → 拆成 our[20] FC + our[21] Softmax

用法:
  python scripts/pc_forward_compare.py \
      --h5  ...str_ww_ref_model.h5 \
      --bin D:/espidf/Dualcore/dataset/train_packed.bin
"""

import argparse, struct, zlib
import numpy as np
import tensorflow as tf
from tensorflow import keras

# =====================================================================
def read_packed_sample(bin_path, sample_idx=0):
    with open(bin_path, 'rb') as f:
        raw = f.read()
    magic, n, T, F, C, _ = struct.unpack('<IIIIII', raw[:24])
    assert magic == 0x44535444, f"bad magic: {magic:08X}"
    feat_start = 24
    feat_bytes = n * T * F * 4
    features = np.frombuffer(raw[feat_start: feat_start + feat_bytes], dtype=np.float32).reshape(n, T, F)
    labels = np.frombuffer(raw[24 + feat_bytes: 24 + feat_bytes + n], dtype=np.uint8)
    sample = features[sample_idx].astype(np.float32)
    label = int(labels[sample_idx])
    print(f"[PC] bin: n={n}  T={T}  F={F}  classes={C}")
    print(f"[PC] sample #{sample_idx}: label={label} ({['yes','no','right'][label]})")
    return sample, label

# =====================================================================
def dump_stats(tag, arr):
    flat = np.ascontiguousarray(arr, dtype=np.float32).flatten()
    n = len(flat)
    mean = float(flat.mean())
    std  = float(flat.std())
    mn   = float(flat.min())
    mx   = float(flat.max())
    crc  = zlib.crc32(flat.tobytes()) & 0xFFFFFFFF
    first8 = flat[:8]
    print(f"  {tag}  out={n:<5d}  mean={mean: .6f}  std={std: .6f}  "
          f"min={mn: .6f}  max={mx: .6f}  CRC={crc:08X}  first8=[", end="")
    for j, v in enumerate(first8):
        print(f"{float(v): .8f}{', ' if j<7 else ''}", end="")
    print("]")

# =====================================================================
def softmax_np(x):
    x = x - x.max()   # 数值稳定
    e = np.exp(x)
    return e / e.sum()

# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5",  required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--idx", type=int, default=0)
    args = ap.parse_args()

    # 1) 读样本
    sample, label = read_packed_sample(args.bin, args.idx)

    # 2) 加载原始 Keras 模型
    full = keras.models.load_model(args.h5, compile=False)
    full.trainable = False
    print(f"\n[PC] Keras model loaded. Total layers: {len(full.layers)}")

    # 3) 创建 multi-output model (含 Input + 所有层)
    all_outputs = [layer.output for layer in full.layers]
    multi = keras.Model(inputs=full.input, outputs=all_outputs)
    multi.trainable = False

    # 4) 准备输入
    x = sample.reshape(1, sample.shape[0], 1, sample.shape[1]).astype(np.float32)
    print(f"[PC] Input tensor: shape={x.shape}  total={x.size} floats")

    # 5) 跑 forward — 一次性拿所有层输出
    outs = multi.predict(x, verbose=0)
    # outs[0] = InputLayer output (= x)
    # outs[1] = DW0 output
    # outs[2] = PW0 output
    # outs[3] = BN0 output
    # outs[4] = ReLU0 (Activation) output
    # outs[5] = Dropout0 output (eval = identity)
    # ...
    # outs[21] = Flatten output
    # outs[22] = Dense(softmax) output

    # 6) 拿到 Dense 层的权重, 手动拆 FC + Softmax
    dense_layer = full.layers[-1]
    assert isinstance(dense_layer, keras.layers.Dense)
    assert dense_layer.activation.__name__ == 'softmax'
    fc_w, fc_b = dense_layer.get_weights()   # weight[32, 3], bias[3]

    flatten_out = outs[21].flatten().astype(np.float32)   # [32]
    fc_raw = (flatten_out @ fc_w + fc_b).astype(np.float32)   # [3]  raw scores (before softmax)
    fc_softmax = softmax_np(fc_raw.astype(np.float64)).astype(np.float32)

    # 7) 逐层 dump, 顺序: DW0,PW0,BN0,ReLU0,Dropout0,DW1,...,BN3,ReLU3,Dropout3,FC,Softmax
    print("\n" + "="*100)
    print("  PC Keras Forward — per-layer activation (eval mode)")
    print("="*100)

    # 我们的 22 层和 Keras outs[] 的映射:
    #  our[0] DW0      ← outs[1]
    #  our[1] PW0      ← outs[2]
    #  our[2] BN0      ← outs[3]
    #  our[3] ReLU0    ← outs[4]
    #  our[4] Dropout0 ← outs[5]
    #  our[5] DW1      ← outs[6]
    #  our[6] PW1      ← outs[7]
    #  our[7] BN1      ← outs[8]
    #  our[8] ReLU1    ← outs[9]
    #  our[9] Dropout1 ← outs[10]
    #  our[10] DW2     ← outs[11]
    #  our[11] PW2     ← outs[12]
    #  our[12] BN2     ← outs[13]
    #  our[13] ReLU2   ← outs[14]
    #  our[14] Dropout2← outs[15]
    #  our[15] DW3     ← outs[16]
    #  our[16] PW3     ← outs[17]
    #  our[17] BN3     ← outs[18]
    #  our[18] ReLU3   ← outs[19]
    #  our[19] Dropout3← outs[20]
    #  our[20] FC      ← 手动算 fc_raw
    #  our[21] Softmax ← 手动算 fc_softmax

    mapping = [
        ("DW0",     1), ("PW0",     2), ("BN0",     3), ("ReLU0",   4), ("Dropout0",5),
        ("DW1",     6), ("PW1",     7), ("BN1",     8), ("ReLU1",   9), ("Dropout1",10),
        ("DW2",    11), ("PW2",    12), ("BN2",    13), ("ReLU2",  14), ("Dropout2",15),
        ("DW3",    16), ("PW3",    17), ("BN3",    18), ("ReLU3",  19), ("Dropout3",20),
    ]

    for i, (name, kidx) in enumerate(mapping):
        arr = outs[kidx]
        dump_stats(f"[{i:2d}] {name:8s}", arr)

    # 最后两层手动
    dump_stats(f"[{20}] FC       ", fc_raw)
    dump_stats(f"[{21}] Softmax  ", fc_softmax)

    print("="*100)
    print(f"\n[PC] FC raw scores:  [{fc_raw[0]:.8f}, {fc_raw[1]:.8f}, {fc_raw[2]:.8f}]")
    print(f"[PC] Softmax logits: [{fc_softmax[0]:.8f}, {fc_softmax[1]:.8f}, {fc_softmax[2]:.8f}]")
    print(f"[PC] Predicted class: {int(np.argmax(fc_softmax))}  (GT label={label})")
    print(f"[PC] Softmax sum:     {float(fc_softmax.sum()):.10f}")

if __name__ == "__main__":
    main()
