# ESP32-S3 DS-CNN 端侧训练工程运行指南

本项目为运行在 **ESP32-S3** 上的 MLPerf Tiny Streaming Wake Word (DS-CNN) FP32 端侧训练原型，支持单核与双核切换执行。

---

## 1. 硬件与软件准备

### 硬件要求
- **开发板**：ESP32-S3（默认配置针对 **ESP32-S3 WROOM-2-N8R8**：8MB Flash + **8MB Octal PSRAM**）
  - 若使用 **Quad PSRAM** 型号（如 N8R2），除修改 `platformio.ini` 外，还需将 `sdkconfig.defaults` 中的 `CONFIG_SPIRAM_MODE_OCT=y` 改为 `CONFIG_SPIRAM_MODE_QUAD=y`。
- **连接线**：带数据传输功能的 USB Type-C 数据线（连接开发板的 UART/USB 串口）。

### 软件环境（从 VS Code + PlatformIO 开始）
1. **安装 VS Code**：前往 [code.visualstudio.com](https://code.visualstudio.com/) 下载并安装。
2. **安装 PlatformIO 插件**：
   - 打开 VS Code，进入左侧扩展商店（`Ctrl+Shift+X`）。
   - 搜索 **`PlatformIO IDE`** 并点击安装（安装完成后重启 VS Code，左侧栏会出现蚂蚁图标）。
3. **打开工程**：
   - 在 VS Code 中选择 `File -> Open Folder...`，打开本工程根目录 `Dualcore/`。
   - 首次打开时，PlatformIO 会自动初始化环境（`espressif32@6.10.0` + `ESP-IDF 5.4.0` 工具链，体积约 1~2 GB，请保持网络畅通并等待右下角状态栏初始化完成）。

---

## 2. 编译、烧录与运行步骤

> 所有命令可在 VS Code 底部状态栏点击对应图标执行，也可在 **PlatformIO Core CLI** 终端（点击左侧蚂蚁图标 → `Miscellaneous` → `New Terminal`）中输入执行。

### 第一步：确认串口号
将 ESP32-S3 连接到电脑：
- **Windows**：打开“设备管理器 -> 端口 (COM 和 LPT)”，确认开发板对应的串口号（例如 `COM9`）。
- **Linux**：通常为 `/dev/ttyUSB0` 或 `/dev/ttyACM0`。

### 第二步：编译并烧录固件
在 PlatformIO 终端执行（首次编译会自动拉取依赖并生成 `esptool.py`）：

```bash
pio run -e sww -t upload
```
*(若未自动识别端口，可加上 `--upload-port COM9` 指定串口)*

### 第三步：烧录数据集到 Flash 分区
固件只包含程序与模型权重，数据集需单独烧录到 `partitions.csv` 定义的 `ds_train` / `ds_val` / `ds_test` 分区。**注意：必须在第二步编译完成后再执行本步**。

- **Windows (PowerShell)**（将 `COM9` 替换为你的实际串口）：
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/burn_datasets.ps1 -Port COM9
  ```
- **Linux / macOS**：
  ```bash
  bash scripts/burn_datasets.sh /dev/ttyUSB0
  ```

> 后续仅修改 C 代码重新执行 `pio run -e sww -t upload` 时，不会擦除已烧录的数据集分区，无需重复执行第三步。

### 第四步：打开串口监视器查看输出
```bash
pio device monitor -b 115200 -p COM9
```
上电或按开发板 `RST` 键后，串口将运行 10 个 Epoch 的端侧 SGD 训练（支持梯度累加与验证集/测试集评估），并输出每轮 `Loss`/`Accuracy`、各层平均耗时及双核负载均衡统计。

### 第五步：单双核日志对比与曲线绘制
分别在 `ENABLE_DUAL=0`（单核）和 `ENABLE_DUAL=1`（双核）下保存串口日志到 `log/<model>/single.txt` 与 `log/<model>/dual.txt` 后，可运行：

```bash
python scripts/compare_bench.py log/sww/single.txt log/sww/dual.txt --md log/sww/compare.md --csv log/sww/layers.csv --plot log/sww/training_curves.png
```

---

## 3. 常用配置开关

| 功能 | 文件位置 | 宏名称 | 说明 |
|---|---|---|---|
| **单核 / 双核切换** | `lib/sww/include/sww_config.h` | `ENABLE_DUAL` | `0` = 单核，`1` = 双核（改后需重新 build & upload） |
| **自适应双核门限** | `lib/sww/include/sww_config.h` | `SWW_DUAL_ADAPTIVE` | `1` = 低于 MACs 门限自动回退单核，`0` = 全卷积层强制双核 |
| **数据布局切换** | `lib/sww/include/sww_layout.h` | `SWW_USE_OPT_LAYOUT` | `1` = `[C, T]` 优化布局，`0` = `[T, C]` 基线布局 |
| **前向统计输出** | `lib/sww/include/sww_config.h` | `SWW_DEBUG_OUTPUT_STATS` | `1` = 打印各层输出 `mean/std`（验证用），`0` = 关闭 |

---

## 4. 目录结构说明

```text
Dualcore/
├── src/main.c                  # 程序入口: 10-Epoch 梯度累加 SGD 训练 + 验证/测试集评估
├── platformio.ini              # PlatformIO 环境配置 ([env:sww])
├── partitions.csv              # 8MB Flash 分区表 (factory / model / ds_train / ds_val / ds_test)
├── sdkconfig.defaults          # ESP32-S3 + Octal PSRAM 默认配置
├── lib/sww/                    # 核心训练库 (模型/算子/双核调度/内存管理/SGD优化器)
├── log/sww/                    # 单双核实测日志、加速比对比报告与训练曲线图
├── dataset/                    # 打包后的二进制数据集 (train / val / test_packed.bin)
├── scripts/                    # 数据集烧录、单双核对比绘图 (compare_bench.py) 及 PC 验证脚本
├── JSA-D-26-01811 (1).pdf      # 论文原稿
└── JSA-D-26-01811-reviews.pdf  # 审稿人意见
```

---

## License

MIT
