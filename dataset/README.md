# Dataset — Streaming Wakeword

MLPerf Tiny Streaming Wakeword DS-CNN 数据集的 **packed binary** 格式，可直接烧录进 ESP32 Flash 分区，mmap 零拷贝访问。

## 文件

| 文件 | 大小 | Flash 分区 | 偏移 | 样本数 |
|------|------|-----------|------|--------|
| `train_packed.bin` | 563 KB | ds_train | 0x210000 | 120 (40/类) |
| `val_packed.bin`   | 94 KB  | ds_val   | 0x310000 | 20 |
| `test_packed.bin`  | 94 KB  | ds_test  | 0x410000 | 20 |

每个样本: 30 帧 × 40 mel bins = **1200 float32** 特征 + **1 uint8** 标签。

标签: `0=yes, 1=no, 2=right` (MLPerf Tiny 3 类 wakeword)。

---

## Packed Bin 格式 (little-endian)

```
偏移 (字节)  长度  字段
0            4     magic         = 0x44535444 ('DSTD')
4            4     num_samples  (uint32)
8            4     time_frames  (= 30)
12           4     num_features (= 40)
16           4     num_classes  (= 3)
20           4     label_offset (= 24 + num_samples * 1200 * 4)
24           ...   num_samples × 1200 × 4 bytes  (float32 features, row-major [N, 1200])
[label_off]  ...   num_samples × 1 byte          (uint8 labels)
```

ESP32 端直接 `mmap` 整个分区。

---

## 溯源链 (Reproducibility)

```
原始数据
  Google Speech Commands v2 + MUSAN 背景噪声
    ↓  scripts/get_dataset.py  (音频增强 + MicroFrontend LFBE)
TF Dataset (中间产物, ~几百 MB)
    ↓  scripts/dataset_export.py  (均衡采样 + 展平 + 写 packed bin)
dataset/*.bin  ← 本文件就是这个
```

模型权重溯源 (完整在 repo 根 README)：
```
str_ww_ref_model.h5 (MLPerf Tiny reference)
    ↓  scripts/export_all.py
lib/sww/include/sww_model.h + sww_weights.h
```

**上游脚本来自 MLPerf Tiny repo**: `git clone https://github.com/mlcommons/tiny.git`
路径: `tiny/benchmark/training/streaming_wakeword/`

从头生成的命令:
```bash
# 1. 下载原始数据集 (Speech Commands v2 + MUSAN)
#    参考 tiny/benchmark/training/streaming_wakeword/README.md

# 2. 生成 TF Dataset
python get_dataset.py --speech_commands_path <sc_v2_dir> --musan_path <musan_dir>

# 3. 导出 packed bin
python scripts/dataset_export.py --saved_dir <tiny>/.../saved_datasets --output_dir dataset/

# 4. (可选) 训练新模型 → 导出权重 header
python scripts/export_all.py --model <path>/str_ww_ref_model.h5 --output_dir lib/sww/include/
```

关键外部依赖: `tensorflow` 2.x, `tensorflow-microfrontend` (LFBE 特征)

---

## 烧录

| 方式 | 命令 |
|------|------|
| **Windows (PowerShell)** | `powershell -ExecutionPolicy Bypass -File scripts/burn_datasets.ps1 -Port COM9` |
| **Linux / macOS** | `bash scripts/burn_datasets.sh /dev/ttyUSB0` |
| **手动** | `esptool.py --chip esp32s3 --port COM9 write_flash 0x210000 dataset/train_packed.bin 0x310000 dataset/val_packed.bin 0x410000 dataset/test_packed.bin` |

脚本自动定位 PlatformIO 自带的 `python` + `esptool.py`。

---

## 验证

PC ↔ ESP32 CRC32 对齐:
```bash
python scripts/pc_verify/verify_model_dataset.py \
    --model <path>/str_ww_ref_model.h5 \
    --dataset_bin dataset/train_packed.bin
```

ESP32 端 UART 会打印每层的 `mean / std / min / max / CRC32`，和 PC 端 diff 一致 = 完全对齐。
