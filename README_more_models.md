# Dual-core training on more MLPerf Tiny models (ESP32-S3)

Two additional projects that reuse the dual-core operator-level runtime idea on other
MLPerf Tiny models. Both build with PlatformIO (`pio run -e ad` / `pio run -e vww`).
They add an SRAM-tiled esp-dsp GEMM (`*_gemm.c`) and a persistent two-core pool.

## `ad-dual-train/` - Anomaly Detection (Deep AutoEncoder, 267,928 params)
FP32 training with Adam on synthetic data; includes a finite-difference gradient check.
Mean per-step time, single core -> dual core:

| Batch | Single (ms) | Dual (ms) | Speedup |
| ---: | ---: | ---: | ---: |
| 32 | 511 | 329 | 1.55x |
| 64 | 667 | 411 | 1.62x |
| 128 | 1025 | 609 | 1.68x |

Logs: `log_baseline.txt` (ported kernels), `log_optimized.txt`.

## `vww-dual-train/` - Visual Wake Words (MobileNetV1-0.25, 96x96x3, 216,322 params)
Batch size 1 (forward + backward + Adam per image), BatchNorm frozen at the pretrained
statistics. Uses the official `vww_96.h5` weights and real COCO val2017 images.

- Pretrained accuracy on 200 test images: 85.00% on both PC (numpy) and ESP32-S3.
- Gradient check (real image): worst relative error 1.6e-3.
- Single vs dual core are bit-identical; per step 837 ms -> 537 ms (1.56x).
- Fine-tuning 3 epochs x 200 images: train loss 0.335 -> 0.250.

Data preparation (needs `numpy h5py pillow`; the 12 MB blob is not committed):

```
cd vww-dual-train/pc
# download vww_96.h5 from mlcommons/tiny benchmark/training/visual_wake_words/trained_models
python export_vww.py                       # writes vww_data.bin
esptool.py --chip esp32s3 --port COMx write_flash -z 0x210000 vww_data.bin
pio run -e vww -t upload --upload-port COMx
```

Requires 16 MB flash and 8 MB Octal PSRAM (see `partitions.csv`, `sdkconfig.defaults`).
`pc/vww_model.py`, `pc/train_vww.py` and `pc/vww01_y_labels.csv` come from
[mlcommons/tiny](https://github.com/mlcommons/tiny) (Apache-2.0).
