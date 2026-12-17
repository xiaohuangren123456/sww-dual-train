# ESP32-S3 DS-CNN 端侧训练工程

本项目为运行在 **ESP32-S3** 上的 MLPerf Tiny Streaming Wake Word (DS-CNN) FP32 端侧训练框架，支持单核/双核并行、通道优先 `[C, T]` 算子优化、`esp-dsp` 加速、自适应双核阈值调度、SRAM 访存对比及 PPK2 能耗测量分支。

---

## 1. 当前实验数据与结论

以下数据均在 **ESP32-S3 (240 MHz, 8MB Octal PSRAM)** 上实测采集（含每轮 Fisher-Yates 样本打乱，训练集 120 样本、验证集 20 样本、测试集 20 样本）：

### 整体性能对比（单核 vs 双核）

| 实验组 | 配置说明 | Forward (单 → 双 / 加速比) | Backward (单 → 双 / 加速比) | F+B 合计 (单 → 双 / 加速比) | 10-Epoch 墙钟 (单 → 双 / 加速比) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **预训练 (PSRAM)** | `SWW_RAND_INIT=0`, 10 Epochs | `20838.79` → `16248.44 us` (**1.28x**) | `61707.43` → `36363.20 us` (**1.70x**) | `82546.22` → `52611.64 us` (**1.57x**) | `109718.10` → `72834.44 ms` (**1.51x**) |
| **随机初始化 (PSRAM)** | `SWW_RAND_INIT=1`, 10 Epochs | `20891.05` → `16265.54 us` (**1.28x**) | `61647.56` → `36364.42 us` (**1.70x**) | `82538.61` → `52629.96 us` (**1.57x**) | `109708.85` → `72864.75 ms` (**1.51x**) |
| **SRAM 暂存 (1 Epoch)** | `SWW_SRAM_STAGE=1`, 预训练 | `17364.57` → `13097.05 us` (**1.33x**) | `54984.48` → `31376.26 us` (**1.75x**) | `72349.05` → `44473.31 us` (**1.63x**) | — |

### 训练收敛效果（10 Epochs, `accum=8`）
- **预训练微调 (`log/sww/`)**：Train Acc `97.50% → 99.17%`，Val Acc 保持 `100.00%`，Test Loss `0.111497 → 0.035947`（Test Acc `95.00%`）。
- **从零随机初始化 (`log/sww_rand/`)**：Train Loss `1.097640 → 0.543635`，Train Acc `33.33% → 76.67%`，Val Acc `30.00% → 75.00%`，Test Acc `30.00% → 80.00%`。

### 核心实验结论
1. **预训练 vs 随机初始化**：两者在逐层耗时、端到端时间与单双核加速比上差异 **< 0.3%**，说明端侧 FP32 算子耗时仅由张量尺寸与访存决定，与权重数值无关。
2. **PSRAM 访存瓶颈与 SRAM 对比**：将参数、激活与梯度暂存至内部 SRAM 后，F+B 耗时在单核/双核下分别提速 **1.14x / 1.18x**，双核加速比从 **1.57x** 提升至 **1.63x**。其中访存最密集的 **PW1 Forward** 耗时从 `7729.94 → 2196.52 us`（单核 **3.52x**）与 `6710.65 → 1151.28 us`（双核 **5.83x**），其双核并行加速比由 PSRAM 下的 **1.15x** 跃升至 SRAM 下的 **1.91x**，证实 SPI PSRAM 总线争用是限制大权重层双核扩展性的关键瓶颈。
3. **负载均衡**：在开启 `SWW_DUAL_ADAPTIVE` 后，双核算子核心计算时间差普遍控制在 **< 1%** 以内。

---

## 2. 硬件与软件准备

### 硬件要求
- **开发板**：ESP32-S3（默认配置针对 **ESP32-S3 WROOM-2-N8R8**：8MB Flash + **8MB Octal PSRAM**）
  - 若使用 **Quad PSRAM** 型号（如 N8R2），除修改 `platformio.ini` 外，还需将 `sdkconfig.defaults` 中的 `CONFIG_SPIRAM_MODE_OCT=y` 改为 `CONFIG_SPIRAM_MODE_QUAD=y`。
- **连接线**：带数据传输功能的 USB Type-C 数据线（连接开发板的 UART/USB 串口）。

### 软件环境（从 VS Code + PlatformIO 开始）
1. **安装 VS Code**：前往 [code.visualstudio.com](https://code.visualstudio.com/) 下载并安装。
2. **安装 PlatformIO 插件**：在 VS Code 扩展商店（`Ctrl+Shift+X`）搜索并安装 **`PlatformIO IDE`**。
3. **打开工程**：使用 `File -> Open Folder...` 打开 `Dualcore/`，等待 PlatformIO 自动初始化 `espressif32@6.10.0` + `ESP-IDF 5.4.0` 工具链。

---

## 3. 编译、烧录与运行步骤

### 第一步：确认串口号并烧录固件
```bash
pio run -e sww -t upload --upload-port COM9
```

### 第二步：烧录数据集到 Flash 分区（仅首次需要）
固件不包含数据集，需在编译完成后将 `dataset/*.bin` 烧录到 `ds_train` / `ds_val` / `ds_test` 分区：
- **Windows (PowerShell)**：
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/burn_datasets.ps1 -Port COM9
  ```
- **Linux / macOS**：
  ```bash
  bash scripts/burn_datasets.sh /dev/ttyUSB0
  ```

### 第三步：查看单次运行串口输出
```bash
pio device monitor -b 115200 -p COM9
```

### 第四步：自动化批量测试与日志分析脚本
- **一键运行全套实验并生成报告**（[scripts/run_all_bench.py](scripts/run_all_bench.py)）：
  自动依次切换 `sww_config.h` 宏、编译烧录、采集串口日志至 `log/`，并调用 `compare_bench.py` 生成 Markdown 与 CSV：
  ```bash
  python scripts/run_all_bench.py --port COM9
  ```
  *(可通过 `--only sww_single sww_dual` 指定运行子集)*
- **单独对比单/双核日志并绘图**（[scripts/compare_bench.py](scripts/compare_bench.py)）：
  ```bash
  python scripts/compare_bench.py log/sww/single.txt log/sww/dual.txt --md log/sww/compare.md --csv log/sww/layers.csv --plot log/sww/training_curves.png
  ```

---

## 4. 常用配置开关（`lib/sww/include/sww_config.h`）

| 宏名称 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `ENABLE_DUAL` | `1` | `0` = 单核执行，`1` = 双核并行 |
| `SWW_RAND_INIT` | `0` | `0` = 加载预训练权重，`1` = Glorot Uniform 随机初始化 |
| `SWW_DUAL_ADAPTIVE` | `1` | `1` = 低于 MACs 门限的层自动回退单核，`0` = 全卷积层强制双核 |
| `SWW_SRAM_STAGE` | `0` | `1` = 内部 SRAM 参数/激活/梯度暂存实验（1 Epoch，无更新），`0` = PSRAM 基线 |
| `SWW_ENERGY_EXP` | `0` | `1` = PPK2 能耗实验模式（静默日志与计时，2s 空载基线 + `GPIO4` 触发窗口），`0` = 正常训练 |
| `SWW_DEBUG_OUTPUT_STATS` | `0` | `1` = 打印前向各层输出统计值，`0` = 关闭 |

---

## 5. 目录结构说明

```text
Dualcore/
├── src/main.c                  # 训练主循环 (Epoch shuffle / 梯度累加 SGD / 评估 / 能耗触发分支)
├── platformio.ini              # PlatformIO 环境配置 ([env:sww])
├── partitions.csv              # 8MB Flash 分区表 (factory / model / ds_train / ds_val / ds_test)
├── sdkconfig.defaults          # ESP32-S3 + Octal PSRAM 默认配置
├── lib/sww/                    # 核心训练库 (统一英文注释的算子/双核调度/运行时/SGD优化器)
├── log/
│   ├── sww/                    # 预训练 (PSRAM) 单/双核日志与对比报告
│   ├── sww_rand/               # 随机初始化 (PSRAM) 单/双核日志与对比报告
│   └── sww_sram/               # SRAM 暂存单/双核日志与对比报告
├── dataset/                    # 打包后的二进制数据集 (train / val / test_packed.bin)
├── scripts/
│   ├── run_all_bench.py        # 自动化批量烧录、串口采集与报告生成脚本
│   ├── compare_bench.py        # 单双核日志解析、加速比汇总与曲线绘制脚本
│   ├── burn_datasets.ps1/.sh   # 数据集分区烧录脚本
│   └── pc_verify/              # PC 端数值对照脚本
├── JSA-D-26-01811 (1).pdf      # 论文原稿
└── JSA-D-26-01811-reviews.pdf  # 审稿人意见
```

---

## License

MIT
