#!/usr/bin/env bash
# burn_datasets.sh — 烧录 packed 数据集到 ESP32-S3 Flash
# 用法: bash scripts/burn_datasets.sh [PORT] [BAUD]
#       PORT 默认 /dev/ttyUSB0, BAUD 默认 115200

set -e
PORT="${1:-/dev/ttyUSB0}"
BAUD="${2:-115200}"

# 脚本所在目录的上一级 = 项目根
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
BINDIR="$PROJECT/dataset"

echo ""
echo "=== Burn Datasets ==="
echo "  Project: $PROJECT"
echo "  BinDir : $BINDIR"
echo "  Port   : $PORT"
echo "  Baud   : $BAUD"
echo ""

for f in train_packed.bin val_packed.bin test_packed.bin; do
    if [ ! -f "$BINDIR/$f" ]; then
        echo "[ERROR] missing dataset/$f"
        exit 1
    fi
done

# 找 esptool (PlatformIO 自带)
PY="$HOME/.platformio/penv/bin/python"
ES="$HOME/.platformio/packages/tool-esptoolpy/esptool.py"
if [ ! -f "$PY" ] || [ ! -f "$ES" ]; then
    echo "[ERROR] PlatformIO not found. Install PlatformIO Core first."
    exit 1
fi

echo "Flashing..."
$PY $ES --chip esp32s3 --port "$PORT" --baud $BAUD write_flash \
    --flash_mode dio --flash_freq 80m --flash_size 8MB \
    0x210000 "$BINDIR/train_packed.bin" \
    0x310000 "$BINDIR/val_packed.bin"   \
    0x410000 "$BINDIR/test_packed.bin"

echo ""
echo "=== SUCCESS ==="