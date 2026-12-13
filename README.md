# ESP32-S3 DS-CNN Dual-core Training

MLPerf Tiny Streaming Wakeword (DS-CNN, 3 classes) 完整 FP32 训练管线，在 ESP32-S3 双核上实现。

单核 baseline + 双核 partition，纯 C 实现，不依赖 CMSIS-DSP。

> **核心贡献**: DW/PW 算子按通道 partition，PW backward dWeight 按 Co 分、dInput 按 Ci 分 → 零 cross-core write conflict，无需 mutex/atomic。

---

## 前置条件

| 项 | 要求 | 说明 |
|----|------|------|
| **硬件** | ESP32-S3 WROOM-2-N8R8 | 8MB Flash + **8MB Octal PSRAM**。其他 S3 板子（如 N8R2）改 `platformio.ini` 里的 flash_size/psram 即可 |
| **USB** | Type-C 数据线 | 供电 + 数据 |
| **软件** | VS Code + PlatformIO 插件 | [platformio.org](https://platformio.org/install/ide?install=vscode) 一键装，自动拉 ESP-IDF 工具链 |
| **Git** | 任意 | clone 用 |

可选：esp-dsp（提供 HiFi4 SIMD 加速），没有也能跑。

---

## 当前状态

| 模块 | 状态 | 备注 |
|------|------|------|
| Forward (单核) | ✅ | CRC32 对齐 PC Keras |
| Forward (双核) | ✅ | DW/PW 按通道分，零写冲突 |
| Backward (单核) | ✅ | 所有 18 个 weight gradient 与 PC mean/std/first8 对齐 |
| Backward (双核) | ✅ | 接口与单核一致，`ENABLE_DUAL` 切换 |
| SGD step | 🔲 | 尚未实现 |
| 训练 epoch loop | 🔲 | 尚未实现 |

### 已知性能瓶颈

PW backward dWeight / dInput 当前使用 cache-hostile 循环顺序 (`oc → ic → t`)，内层跨 PSRAM stride Co/Ci 跳变导致大量 cache miss。

实测：

| 层 | 单核 | 双核 wall | 加速比 |
|----|------|----------|--------|
| PW0 backward | 6.9 ms | 3.9 ms | **1.8x** |
| PW1 backward | 213 ms | 207 ms | **1.03x** ⚠️ |
| PW2 backward | 134 ms | 130 ms | **1.03x** ⚠️ |

DW backward 无此问题（per-channel 写入天然不冲突），加速比 ~1.7x 符合预期。

解法：把 dWeight 循环从 `oc → ic → t` 改为 `t → oc → ic`，可降 cache miss 25x。

---

## 快速开始

```bash
# Build & Flash
pio run -e sww -t upload

# 烧录数据集 (PowerShell / bash 二选一)
powershell -ExecutionPolicy Bypass -File scripts/burn_datasets.ps1 -Port COM9
bash scripts/burn_datasets.sh /dev/ttyUSB0

# Monitor
pio device monitor -b 115200 -p COM9
```

**单核/双核切换**: 修改 `lib/sww/include/sww_config.h` 里的 `ENABLE_DUAL` (0=单核, 1=双核)。

---

## 模型

DS-CNN, 22 层, 3 类 (yes/no/right)，1D Conv，valid padding：

```
Input[30×40] = 1200 floats
DW0(C=40,K=3) → PW0(40→128) → BN0 → ReLU0 → Dropout0       (out_len=28)
DW1(C=128,K=5) → PW1(128→128) → BN1 → ReLU1 → Dropout1    (out_len=24)
DW2(C=128,K=10) → PW2(128→128) → BN2 → ReLU2 → Dropout2   (out_len=15)
DW3(C=128,K=15) → PW3(128→32) → BN3 → ReLU3 → Dropout3    (out_len=1)
Flatten → FC(32→3) → Softmax
```

权重 47707 floats = 186.4 KB (FP32)。

---

## 双核 Partition 策略

| 算子 | Forward | Backward dWeight | Backward dInput |
|------|---------|-----------------|----------------|
| DW Conv1D | C/2 | C/2 | C/2 |
| PW Conv1D | Co/2 | **Co/2** | **Ci/2** |
| BN | *(待实现)* | *(待实现)* | *(待实现)* |

PW backward dWeight 和 dInput 按**不同轴**划分 → 两个 worker 写完全不相交的 buffer，零 cross-core write conflict。

### 调度模型

两个常驻 FreeRTOS worker task + 4 个 binary semaphore：

```
主核:   写 s_args[0]/[1] → Give launch[0] → Give launch[1]
                              Take done[0]  ← ← ← worker 完成
                              Take done[1]
                              读 s_args[0]/[1].exec_us

worker: while(1) {
            Take launch[i] → 执行 kernel → 写 exec_us → Give done[i]
        }
```

无 fallback、无 timeout — 出问题直接挂死，便于 debug。

---

## 项目结构

```
Dualcore/
├── src/main.c                        # 入口: init → forward → backward (待加 SGD)
├── platformio.ini                    # PlatformIO 配置
├── partitions.csv                    # Flash 分区表 (ds_train / ds_val / ds_model)
├── sdkconfig.defaults
│
├── lib/sww/                          # 核心库
│   ├── include/
│   │   ├── sww_config.h              # 层枚举, ENABLE_DUAL, BN_EPSILON
│   │   ├── sww_model.h               # 层 shape / K / C 常量
│   │   ├── sww_weights.h             # 权重数组 (export_all.py 生成)
│   │   ├── sww_ops.h                 # 纯 C 算子 (7 forward + 7 backward)
│   │   ├── sww_dual.h                # 双核算子 (接口与 sww_ops 对齐)
│   │   ├── sww_runtime.h             # pingpong + PSRAM pool 内存管理
│   │   ├── sww_model_loader.h        # 权重 → PSRAM, 层表构建
│   │   ├── sww_dataset_loader.h      # Flash 分区 mmap 数据集
│   │   ├── sww_model_forward.h       # forward 串联 + profiling
│   │   ├── sww_model_backward.h      # backward 串联
│   │   └── sww_optimizer.h           # SGD (待实现)
│   └── src/                          # 对应 .c
│
├── dataset/                          # 训练/验证/测试 packed bin
│   ├── train_packed.bin              (n=100, 563 KB)
│   ├── val_packed.bin                (n=10,  94 KB)
│   └── test_packed.bin               (n=10,  94 KB)
│
├── scripts/
│   ├── burn_datasets.ps1 / .sh       # 刷数据集到 Flash 分区
│   ├── export_all.py                 # Keras h5 → sww_model.h + sww_weights.h
│   ├── dataset_export.py             # TF Dataset → packed bin
│   ├── get_dataset.py                # 原始音频 → TF Dataset
│   └── pc_verify/                    # PC 端验证脚本 (已对齐, 归档)
│       ├── pc_backward_compare.py    # PC ↔ ESP32 backward gradient 对比
│       ├── pc_forward_compare.py     # PC ↔ ESP32 forward 输出对比
│       └── verify_model_dataset.py   # 权重/数据集 CRC32 验证
│
└── components/esp-dsp/               # 乐鑫 DSP (保留, 未直接使用)
```

---

## 验证

所有 weight gradient 逐张量与 PC Keras `GradientTape` 对齐（mean/std/first8 完全一致）。验证流程：

```bash
# PC 端
python scripts/pc_verify/pc_backward_compare.py \
    --h5 path/to/str_ww_ref_model.h5 \
    --bin dataset/train_packed.bin --idx 0

# ESP32 端 (ENABLE_DUAL=0 或 1 都行, 结果一致)
# Monitor 输出逐层 weight gradient mean/std/CRC32 → diff 两边
```

---

## 硬件要求

- ESP32-S3 WROOM-2-N8R8 (8MB Flash + 8MB Octal PSRAM)
- 240MHz Dual-core Xtensa LX7
- PlatformIO + ESP-IDF framework

---

## License

MIT
