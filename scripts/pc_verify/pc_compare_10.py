#!/usr/bin/env python
"""
PC 端前 10 个样本 Forward + Backward 批量对照脚本
=================================================
只加载一次 Keras 模型, 输出 sample[0..9] 的:
  1. 逐层 forward output mean/std (eval mode)
  2. FC raw logits + Softmax CCE loss
  3. 所有 trainable weight 的梯度 mean/std/min/max
用于与 ESP32-S3 端 `sww_verify` 输出逐项对比.
"""

import argparse
import struct
import numpy as np
import tensorflow as tf
from tensorflow import keras


def read_packed_dataset(bin_path, n_samples=10):
    with open(bin_path, "rb") as f:
        raw = f.read()
    magic, n, T, F, C, _ = struct.unpack("<IIIIII", raw[:24])
    assert magic == 0x44535444, f"bad magic: {magic:08X}"
    feat_bytes = n * T * F * 4
    features = np.frombuffer(raw[24 : 24 + feat_bytes], dtype=np.float32).reshape(n, T, F)
    labels = np.frombuffer(raw[24 + feat_bytes : 24 + feat_bytes + n], dtype=np.uint8)
    k = min(n, n_samples)
    return features[:k].copy(), labels[:k].copy()


def stats_str(arr):
    flat = np.ascontiguousarray(arr, dtype=np.float32).flatten()
    return (
        f"n={len(flat):<5d} mean={float(flat.mean()): .6f} "
        f"std={float(flat.std()): .6f} min={float(flat.min()): .6f} max={float(flat.max()): .6f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=r"D:\espidf\tiny-master\benchmark\training\streaming_wakeword\trained_models\str_ww_ref_model.h5")
    ap.add_argument("--bin", default=r"D:\espidf\Dualcore\dataset\train_packed.bin")
    ap.add_argument("--num", type=int, default=10)
    args = ap.parse_args()

    features, labels = read_packed_dataset(args.bin, args.num)
    full = keras.models.load_model(args.h5, compile=False)
    full.trainable = False

    multi = keras.Model(inputs=full.input, outputs=[l.output for l in full.layers])
    multi.trainable = False
    fc_w, fc_b = full.layers[-1].get_weights()

    layer_names = [
        "DW0", "PW0", "BN0", "ReLU0", "Dropout0",
        "DW1", "PW1", "BN1", "ReLU1", "Dropout1",
        "DW2", "PW2", "BN2", "ReLU2", "Dropout2",
        "DW3", "PW3", "BN3", "ReLU3", "Dropout3",
        "FC", "Softmax",
    ]

    full_train = keras.models.load_model(args.h5, compile=False)
    full_train.trainable = True
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)

    for idx in range(len(features)):
        sample = features[idx]
        label = int(labels[idx])
        x = sample.reshape(1, sample.shape[0], 1, sample.shape[1]).astype(np.float32)

        outs = multi(x, training=False)
        flat_21 = outs[21].numpy().flatten().astype(np.float32)
        fc_raw = (flat_21 @ fc_w + fc_b).astype(np.float32)
        probs = outs[22].numpy().flatten().astype(np.float32)

        print(f"================ PC SAMPLE {idx} (label={label}) ================")
        for li in range(20):
            arr = outs[li + 1].numpy()
            print(f"  [{li:02d}] {layer_names[li]:<8s} out[{arr.size}]: mean={float(arr.mean()):.6f} std={float(arr.std()):.6f}")
        print(f"  [20] {'FC':<8s} out[3]: mean={float(fc_raw.mean()):.6f} std={float(fc_raw.std()):.6f}")
        print(f"  [21] {'Softmax':<8s} out[3]: mean={float(probs.mean()):.6f} std={float(probs.std()):.6f}")

        x_tf = tf.constant(x)
        with tf.GradientTape() as tape:
            pred = full_train(x_tf, training=False)
            loss = loss_fn(tf.constant([label], dtype=tf.int64), pred)

        print(f"sample[{idx}] label={label} logits=[{fc_raw[0]:.6f}, {fc_raw[1]:.6f}, {fc_raw[2]:.6f}] loss={float(loss.numpy()):.8f}")

        grads = tape.gradient(loss, full_train.trainable_weights)
        wi = 0
        for ki, layer in enumerate(full_train.layers):
            tw = layer.trainable_weights
            if not tw:
                continue
            for w in tw:
                g = grads[wi].numpy()
                wi += 1
                print(f"  [{ki:02d}] {type(layer).__name__:<18s} {w.name:<30s} {stats_str(g)}")


if __name__ == "__main__":
    main()
