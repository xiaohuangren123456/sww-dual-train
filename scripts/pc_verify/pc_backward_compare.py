#!/usr/bin/env python
"""
PC 端 Weight Gradient dump — 和 ESP32 backward 对照
====================================================
只算 weight gradient (dWeight, dBias, dgamma, dbeta) — 这是最核心的验证对象.
dInput 不 dump (ESP32 端 backward 里中间 dInput 存在 pingpong 里, 逐层复用).

用法:
  python scripts/pc_backward_compare.py \
      --h5  D:/espidf/tiny-master/.../str_ww_ref_model.h5 \
      --bin D:/espidf/Dualcore/dataset/train_packed.bin
"""

import argparse, struct, zlib
import numpy as np
import tensorflow as tf
from tensorflow import keras

def read_packed_sample(bin_path, sample_idx=0):
    with open(bin_path, 'rb') as f:
        raw = f.read()
    magic, n, T, F, C, _ = struct.unpack('<IIIIII', raw[:24])
    assert magic == 0x44535444
    feat_bytes = n * T * F * 4
    features = np.frombuffer(raw[24: 24+feat_bytes], dtype=np.float32).reshape(n, T, F)
    labels = np.frombuffer(raw[24+feat_bytes:], dtype=np.uint8)
    return features[sample_idx].astype(np.float32), int(labels[sample_idx])

def dump(name, arr):
    flat = np.ascontiguousarray(arr, dtype=np.float32).flatten()
    n = len(flat)
    if n == 0:
        print(f"  {name}: (empty)")
        return
    mean = float(flat.mean())
    std  = float(flat.std())
    mn, mx = float(flat.min()), float(flat.max())
    crc = zlib.crc32(flat.tobytes()) & 0xFFFFFFFF
    first8 = flat[:8]
    shape_str = str(arr.shape)
    print(f"  {name:36s}  shape={shape_str:20s}  n={n:<7d}  mean={mean: .6f}  std={std: .6f}  "
          f"min={mn: .6f}  max={mx: .6f}  CRC={crc:08X}  first8=[", end="")
    for j, v in enumerate(first8):
        print(f"{float(v): .8f}{', ' if j<len(first8)-1 else ''}", end="")
    print("]")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5",  required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--idx", type=int, default=0)
    args = ap.parse_args()

    # 1. 读样本
    sample, label = read_packed_sample(args.bin, args.idx)
    x_np = sample.reshape(1, sample.shape[0], 1, sample.shape[1]).astype(np.float32)
    print(f"[PC] sample #{args.idx}: label={label} ({['yes','no','right'][label]})  x.shape={x_np.shape}")

    # 2. 加载模型
    full = keras.models.load_model(args.h5, compile=False)

    # 3. GradientTape
    full.trainable = True
    x_tf = tf.constant(x_np)

    with tf.GradientTape() as tape:
        logits = full(x_tf, training=False)
        label_tf = tf.constant([label], dtype=tf.int64)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)(
            label_tf, logits)

    logits_val = logits.numpy().flatten()
    loss_val = float(loss.numpy())
    print(f"[PC] logits: [{logits_val[0]:.8f}, {logits_val[1]:.8f}, {logits_val[2]:.8f}]")
    print(f"[PC] argmax={int(np.argmax(logits_val))}  GT={label}")
    print(f"[PC] CCE loss (from_logits=False): {loss_val:.10f}")

    # 4. 算 weight grads
    grads = tape.gradient(loss, full.trainable_weights)

    print("\n" + "="*120)
    print("  PC Keras Weight Gradients (eval mode, sample #0, CCE loss)")
    print("="*120)

    # full.trainable_weights 顺序 = Keras 层权重顺序
    # 遍历 full.layers, 每层拿 trainable_weights 对应的 grad
    wi = 0
    for ki, layer in enumerate(full.layers):
        tw = layer.trainable_weights
        if len(tw) == 0:
            continue

        layer_name = layer.name
        layer_type = type(layer).__name__
        prefix = f"[{ki:2d}] {layer_type:20s} {layer_name:28s}"

        for wi_in_layer, w in enumerate(tw):
            g = grads[wi]
            wi += 1
            if g is None:
                print(f"  {prefix} weight[{wi_in_layer}] = None (不参与 loss)")
                continue
            arr = g.numpy()
            weight_kind = "weight" if "kernel" in w.name else "bias" if "bias" in w.name else "other"
            dump(f"{prefix} d{weight_kind}", arr)

    print("="*120)
    print(f"\n[PC] 权重梯度总数: {wi}")
    print(f"[PC] 权重总数: {len(full.trainable_weights)}")

if __name__ == "__main__":
    main()
