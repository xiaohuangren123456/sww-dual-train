# Dataset — Streaming Wakeword

MLPerf Tiny Streaming Wakeword 数据集的 **packed binary** 格式版本，可直接烧录进 ESP32 Flash 分区。

## 文件

| 文件 | 大小 | Flash 分区偏移 | 样本数 |
|------|------|---------------|--------|
| `train_packed.bin` | 563 KB | 0x210000 | 120 (40 per class) |
| `val_packed.bin`   | 94 KB  | 0x310000 | 20 |
| `test_packed.bin`  | 94 KB  | 0x410000 | 20 |

每个样本: 30 帧 × 40 mel bins = 1200 float32 特征 + 1 uint8 标签。

---

## 完整溯源链 (Reproducibility)

```
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. 原始音频数据 (公开)                                                  │
│    Google Speech Commands v2  ← https://arxiv.org/abs/1804.03204      │
│    MUSAN 背景噪声            ← https://arxiv.org/abs/1510.08484       │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ get_dataset.py  ← 脚本在本项目 scripts/
                                 │  (音频增强 + MicroFrontend LFBE 特征提取)
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. TF Dataset (中间产物, ~几百 MB)                                      │
│    saved_datasets/sww_train/  sww_val/  sww_test/                       │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ dataset_export.py  ← 脚本在本项目 scripts/
                                 │  (均衡采样 + 展平 + 写 packed bin)
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. 本项目 dataset/*.bin  ← 你现在看到的就是这个                          │
│    train_packed.bin  val_packed.bin  test_packed.bin                   │
└─────────────────────────────────────────────────────────────────────────┘
```

### 模型权重溯源链

```
┌─────────────────────────────────────────────────────────────────────────┐
│ keras_model.py  ← DW+PW+BN 1D Depthwise Separable CNN, 3 classes      │
│ train.py        ← float32 训练 (可选 QAT 量化感知训练)                 │
│   ↓ 训练                                                                 │
│ trained_models/str_ww_ref_model.h5  (Keras 原始权重, ~2MB)              │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ export_all.py  ← 脚本在本项目 scripts/
                                 │  (权重转置/reshape → C const float[])
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ lib/sww/include/sww_model.h    ← #define 所有层 shape / K / C / ...   │
│ lib/sww/include/sww_weights.h   ← const float dw0_w[120] = {...};      │
└─────────────────────────────────────────────────────────────────────────┘
```

### 上游依赖 (如果想从头生成)

所有原始脚本来自 MLPerf Tiny repo:
```
git clone https://github.com/mlcommons/tiny.git
# → tiny/benchmark/training/streaming_wakeword/
```

关键外部依赖:
| 依赖 | 用途 |
|------|------|
| `tensorflow` 2.x | 数据处理 + 模型训练 |
| `tensorflow-microfrontend` | LFBE 音频特征 (替代 MFCC) |
| `tensorflow-model-optimization` | QAT (可选) |
| `Speech Commands v2` | 原始 .wav 文件 (~2GB) |
| `MUSAN` | 背景噪声 .wav 文件 |

### 从头生成的命令 (摘要)

```bash
# Step 1: 下载原始数据集
# 参考 tiny/benchmark/training/streaming_wakeword/README.md

# Step 2: 生成 TF Dataset (在 tiny repo 目录下)
python get_dataset.py --speech_commands_path <sc_v2_dir> --musan_path <musan_dir>

# Step 3: 训练模型 (可选, 已有 str_ww_ref_model.h5 可跳过)
python train.py

# Step 4: 导出 packed bin (在 Dualcore 项目根)
python scripts/dataset_export.py --saved_dir <tiny>/.../saved_datasets --output_dir dataset/

# Step 5: 导出权重 header
python scripts/export_all.py --model <tiny>/.../str_ww_ref_model.h5 --output_dir lib/sww/include/
```

---

## Packed Bin 格式

全部 **little-endian**，与 ESP32 端 `struct.unpack('<6I', header)` 完全一致。

```
偏移 (字节)  长度    字段
0            4       magic       = 0x44535444 ('DSTD')
4            4       num_samples (uint32)
8            4       time_frames (= 30)
12           4       num_features (= 40)
16           4       num_classes  (= 3)
20           4       label_offset  (= 24 + num_samples * 1200 * 4)
24           ...     num_samples × 1200 × 4 bytes (float32 features, row-major [N, 1200])
[label_off]  ...     num_samples × 1 byte (uint8 labels: 0=Marvin  1=Silence  2=Unknown)
```

ESP32 端直接 `mmap` 整个分区，零拷贝访问。

---

## 烧录

| 方式 | 命令 |
|------|------|
| **Windows (PowerShell)** | `powershell -ExecutionPolicy Bypass -File scripts/burn_datasets.ps1 -Port COM9 -Baud 115200` |
| **Linux / macOS** | `bash scripts/burn_datasets.sh /dev/ttyUSB0 115200` |
| **手动单命令** | `esptool.py --chip esp32s3 --port COM9 write_flash 0x210000 dataset/train_packed.bin 0x310000 dataset/val_packed.bin 0x410000 dataset/test_packed.bin` |

脚本自动定位 PlatformIO 自带的 `python` + `esptool.py`，不硬编码用户路径。

---

## 验证 (烧录后)

1. 烧录固件: `pio run -t upload -e sww`
2. 打开串口: `pio device monitor -b 115200 -p COM9`
3. UART 会打印 `[MODEL]` 和 `[DATASET]` 行，包含 mean / std / min / max / first8 / **CRC32**
4. PC 端跑:
   ```bash
   python scripts/verify_model_dataset.py \
       --model <path>/str_ww_ref_model.h5 \
       --dataset_bin dataset/train_packed.bin
   ```
5. 两边 grep 出 `[MODEL]` / `[DATASET]` 行 diff，CRC32 一致 = 完全对齐