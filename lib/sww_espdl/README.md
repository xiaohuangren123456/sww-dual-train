# sww_espdl — 独立 ESP-DL INT8 推理对比实验模块

本模块与 `lib/sww/`（FP32 训练/推理框架）完全解耦，用于运行 ESP-DL 官方 INT8 (`.espdl`) 推理并与现有划分方案对比。

## 前置依赖（需下载）
1. **PC 端量化工具**：`pip install esp-ppq tf2onnx onnx`
2. **ESP32 端推理库**：在工程中引入 `espressif/esp-dl`（通过 `idf_component.yml` 自动拉取，或克隆至 `components/esp-dl`）。

## 实施步骤
1. 使用 `tf2onnx` 将 Keras `.h5` 导出为 `.onnx`。
2. 使用 `esp-ppq` (`espdl_quantize_onnx`, `target="esp32s3"`, `quant_type="w8a8"`) 生成 `.espdl`。
3. 在 `src/` 实现 `sww_espdl_infer.cpp`，调用 `dl::Model` 执行 `RUNTIME_MODE_SINGLE_CORE` 与 `RUNTIME_MODE_MULTI_CORE`。
4. 在 `platformio.ini` 新增独立环境（如 `[env:sww_espdl]`）或条件宏，避免影响原 FP32 训练构建。
