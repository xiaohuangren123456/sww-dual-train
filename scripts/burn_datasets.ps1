# burn_datasets.ps1 — 烧录 packed 数据集 bin 到 ESP32-S3 Flash 分区
# 放在项目 scripts/ 目录, PowerShell 5 执行.
#
# 用法:
#   .\burn_datasets.ps1                     # 默认 COM9 115200
#   .\burn_datasets.ps1 -Port COM5 -Baud 921600

param(
    [string]$Port = "COM9",
    [int]   $Baud = 115200
)

# ============================================================
# 1. 定位项目 dataset/ 目录
# ============================================================
$Project = Split-Path $PSScriptRoot -Parent
$BinDir  = Join-Path $Project "dataset"

Write-Host ""
Write-Host "=== Burn Datasets ===" -ForegroundColor Cyan
Write-Host "  Project: $Project"
Write-Host "  BinDir : $BinDir"
Write-Host "  Port   : $Port"
Write-Host "  Baud   : $Baud"
Write-Host ""

if (-not (Test-Path $BinDir)) {
    Write-Host "[ERROR] dataset/ not found at: $BinDir" -ForegroundColor Red
    exit 1
}

# ============================================================
# 2. 找 esptool
# ============================================================
$PY = "$env:USERPROFILE\.platformio\penv\Scripts\python.exe"
$ES = "$env:USERPROFILE\.platformio\packages\tool-esptoolpy\esptool.py"

if (-not (Test-Path $PY)) {
    Write-Host "[ERROR] PlatformIO python not found at $PY" -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $ES)) {
    Write-Host "[ERROR] esptool.py not found at $ES (build once first)" -ForegroundColor Red
    exit 1
}

Write-Host "  Python : $PY"
Write-Host "  Esptool: $ES"
Write-Host ""

# ============================================================
# 3. 烧录 (不带 flash_mode/freq/size — 数据分区不需要这些!)
# ============================================================
$Targets = @(
    @{ Off = 0x210000; File = Join-Path $BinDir "train_packed.bin" },
    @{ Off = 0x310000; File = Join-Path $BinDir "val_packed.bin"   },
    @{ Off = 0x410000; File = Join-Path $BinDir "test_packed.bin"  }
)

foreach ($t in $Targets) {
    if (-not (Test-Path $t.File)) {
        Write-Host "[ERROR] missing: $($t.File)" -ForegroundColor Red
        exit 1
    }
}

Write-Host "Flashing..." -ForegroundColor Yellow

$argList = @("--chip", "esp32s3",
             "--port", $Port,
             "--baud", "$Baud",
             "--before", "default_reset",
             "--after", "hard_reset",
             "write_flash",
             "--verify")

foreach ($t in $Targets) {
    $argList += ("0x{0:X}" -f $t.Off)
    $argList += $t.File
}

& $PY $ES @argList

if ($LASTEXITCODE -ne 0) {
    Write-Host "[FAILED] esptool exited code $LASTEXITCODE" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "=== Verifying ===" -ForegroundColor Cyan

# ============================================================
# 4. 烧完立刻读回每个分区前 4 字节 magic 验证
# ============================================================
$MAGIC_EXPECT = 0x44535444  # 'DSTD'

foreach ($t in $Targets) {
    $label = Split-Path $t.File -Leaf
    $tmpBin = Join-Path $env:TEMP "verify_$(Get-Random).bin"

    & $PY $ES --chip esp32s3 --port $Port --baud $Baud --before default_reset read_flash $t.Off 4 $tmpBin 2>&1 | Out-Null

    if ((Test-Path $tmpBin) -and (Get-Item $tmpBin).Length -eq 4) {
        $bytes = [System.IO.File]::ReadAllBytes($tmpBin)
        $magic = [BitConverter]::ToUInt32($bytes, 0)
        if ($magic -eq $MAGIC_EXPECT) {
            Write-Host ("  OK  {0} (0x{1:X} magic=0x{2:X8})" -f $label, $t.Off, $magic) -ForegroundColor Green
        } else {
            Write-Host ("  FAIL {0} (0x{1:X} magic=0x{2:X8} expect 0x44535444)" -f $label, $t.Off, $magic) -ForegroundColor Red
        }
        Remove-Item $tmpBin -Force -ErrorAction SilentlyContinue
    } else {
        Write-Host ("  SKIP {0} — could not read back" -f $label) -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "=== DONE ===" -ForegroundColor Green
