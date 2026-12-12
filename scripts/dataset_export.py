#!/usr/bin/env python
"""
从 get_dataset.py 产出的 saved_datasets/ 目录读 TF Dataset,
直接做 1:1:1 均衡采样 + 写 ESP32 友好的 .bin 文件。

跳过中间 .npz 格式, 一条命令从 TF Dataset → bin。

用法:
    python dataset_export.py \
        --saved_dir ./saved_datasets \
        --output_dir ./bin \
        --n_train=120 --n_val=20 --n_test=20
"""

import argparse, os, struct, json
import numpy as np

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf


# ESP32 端 struct 对齐, little-endian
HEADER_FORMAT = '<IIIIII'     # 6 × uint32 = 24 bytes
HEADER_SIZE   = struct.calcsize(HEADER_FORMAT)
MAGIC         = 0x44535444    # 'DSTD'


def load_tf_dataset(path):
    ds = tf.data.Dataset.load(path)
    # 展平 batch 维度: get_dataset.py 里用了 .batch(100)
    ds = ds.unbatch()

    feats, labs = [], []
    for elem in ds:
        f = elem[0].numpy().astype(np.float32)   # [30, 1, 40]
        l = elem[1].numpy().astype(np.float32)   # [3]
        feats.append(f)
        labs.append(l)

    # 统一 shape (处理极端情况, 比如 silence 样本)
    target_shape = feats[0].shape
    T_target = target_shape[0]
    F_target = target_shape[-1]

    normalized = []
    for f in feats:
        T = f.shape[0]
        if T != T_target:
            new_f = np.zeros(target_shape, dtype=np.float32)
            offset = max(0, (T - T_target) // 2)
            copy_len = min(T, T_target)
            new_f[:copy_len, :, :] = f[offset:offset+copy_len, :, :]
            normalized.append(new_f)
        else:
            normalized.append(f)

    f = np.stack(normalized, axis=0)
    l = np.stack(labs,   axis=0)
    c = np.argmax(l, axis=1)

    print(f"  shape: {f.shape}, dtype={f.dtype}")
    return f, l, c


def select_balanced(features, labels, class_ids, n_total, seed=42):
    rng = np.random.RandomState(seed)
    n_per_class = n_total // 3
    remainder   = n_total - n_per_class * 3

    sel_f, sel_l, sel_c = [], [], []
    for cls in range(3):
        idx = np.where(class_ids == cls)[0]
        n_pick = n_per_class + (1 if cls < remainder else 0)

        if len(idx) < n_pick:
            picked = rng.choice(idx, size=n_pick, replace=True)
        else:
            picked = rng.choice(idx, size=n_pick, replace=False)

        sel_f.append(features[picked])
        sel_l.append(labels[picked])
        sel_c.append(class_ids[picked])

    f = np.concatenate(sel_f, axis=0)
    l = np.concatenate(sel_l,   axis=0)
    c = np.concatenate(sel_c,   axis=0)

    shuffle = rng.permutation(len(c))
    return f[shuffle], l[shuffle], c[shuffle]


def write_packed_bin(path, features_flat, labels_uint8, time_frames, num_features):
    N = features_flat.shape[0]
    offset_feat = HEADER_SIZE
    offset_lab   = offset_feat + features_flat.nbytes

    header = struct.pack(
        HEADER_FORMAT,
        MAGIC,
        N,
        time_frames,
        num_features,
        3,   # num_classes
        offset_lab,
    )

    with open(path, 'wb') as f:
        f.write(header)
        f.write(features_flat.tobytes())
        f.write(labels_uint8.tobytes())

    return offset_feat, offset_lab, N


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--saved_dir',  default='./saved_datasets')
    p.add_argument('--output_dir', default='./bin')
    p.add_argument('--n_train',    type=int, default=120)
    p.add_argument('--n_val',      type=int, default=20)
    p.add_argument('--n_test',     type=int, default=20)
    p.add_argument('--seed',       type=int, default=42)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    label_map = {0: 'Marvin', 1: 'Silence', 2: 'Unknown'}

    print("=" * 60)
    print("数据集导出 (TF Dataset → 均衡采样 → ESP32 packed bin)")
    print("=" * 60)

    for split, subdir, n in [('train', 'sww_train', args.n_train),
                              ('val',   'sww_val',   args.n_val),
                              ('test',  'sww_test',  args.n_test)]:
        path = os.path.join(args.saved_dir, subdir)
        if not os.path.exists(path):
            print(f"[跳过] {path} 不存在")
            continue

        print(f"\n[{split}] 加载 TF Dataset: {path}")
        features, labels, class_ids = load_tf_dataset(path)
        unique, counts = np.unique(class_ids, return_counts=True)
        print(f"  原始: {features.shape}  dtype={features.dtype}")
        print(f"  原始分布: { {label_map[int(u)]: int(c) for u, c in zip(unique, counts)} }")

        f_sel, l_sel, c_sel = select_balanced(features, labels, class_ids, n, seed=args.seed)
        unique2, counts2 = np.unique(c_sel, return_counts=True)
        print(f"  采样后: total={len(c_sel)}, 分布={ {label_map[int(u)]: int(c) for u, c in zip(unique2, counts2)} }")

        # 展平: [N, 30, 1, 40] → [N, 1200]
        N = f_sel.shape[0]
        T = f_sel.shape[1]   # 30
        F = f_sel.shape[3]   # 40
        features_flat = f_sel.reshape(N, -1)    # [N, 1200]
        labels_uint8  = c_sel.astype(np.uint8) # [N]

        # 写原始 bin (方便对比/调试)
        feat_path = os.path.join(args.output_dir, f'{split}_features.bin')
        lab_path  = os.path.join(args.output_dir, f'{split}_labels_uint8.bin')
        features_flat.tofile(feat_path)
        labels_uint8.tofile(lab_path)

        # 写 packed bin (ESP32 直接用)
        packed_path = os.path.join(args.output_dir, f'{split}_packed.bin')
        offset_feat, offset_lab, N_out = write_packed_bin(
            packed_path, features_flat, labels_uint8, T, F)

        feat_bytes  = os.path.getsize(feat_path)
        lab_bytes   = os.path.getsize(lab_path)
        packed_bytes = os.path.getsize(packed_path)

        print(f"  原始 bin:   {feat_bytes:,} B ({feat_bytes/1024:.1f} KB) + {lab_bytes} B")
        print(f"  packed bin: {packed_bytes:,} B ({packed_bytes/1024:.1f} KB)")
        print(f"  header:     magic=0x{MAGIC:08X}, num_samples={N_out}, T={T}, F={F}")
        print(f"              offset_features={offset_feat}, offset_labels={offset_lab}")

        # 写 meta JSON (ESP32 可选参考)
        meta = {
            'split': split,
            'num_samples': int(N_out),
            'time_frames': int(T),
            'num_features': int(F),
            'num_classes': 3,
            'features_per_sample': int(T * F),
            'file_offset_features': offset_feat,
            'file_offset_labels': offset_lab,
            'file_size_total': packed_bytes,
            'class_names': ['Marvin', 'Silence', 'Unknown'],
        }
        meta_path = os.path.join(args.output_dir, f'{split}_meta.json')
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)

    print(f"\n完成! 所有文件在: {os.path.abspath(args.output_dir)}/")


if __name__ == '__main__':
    main()
