#!/usr/bin/env python3
"""
run_all_bench.py - Automated ESP32-S3 benchmark runner.

Sequentially configures sww_config.h, builds & flashes via PlatformIO,
captures serial output until 'Training done.', saves logs under log/,
and runs scripts/compare_bench.py for each experiment group.

Usage:
    python scripts/run_all_bench.py --port COM9
    python scripts/run_all_bench.py --port COM9 --only sww_single sww_rand_single sww_sram_single sww_sram_dual
"""

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import serial

ROOT = Path(__file__).resolve().parent.parent
CONFIG_H = ROOT / "lib" / "sww" / "include" / "sww_config.h"

EXPERIMENTS = [
    ("sww_single",      "log/sww/single.txt",      0, 0, 0),
    ("sww_dual",        "log/sww/dual.txt",        1, 0, 0),
    ("sww_rand_single", "log/sww_rand/single.txt", 0, 1, 0),
    ("sww_rand_dual",   "log/sww_rand/dual.txt",   1, 1, 0),
    ("sww_sram_single", "log/sww_sram/single.txt", 0, 0, 1),
    ("sww_sram_dual",   "log/sww_sram/dual.txt",   1, 0, 1),
]


def find_pio() -> str:
    candidate = Path.home() / ".platformio" / "penv" / "Scripts" / "pio.exe"
    if candidate.exists():
        return str(candidate)
    return "pio"


def set_config_macros(text: str, enable_dual: int, rand_init: int, sram_stage: int) -> str:
    text = re.sub(r"(#define\s+ENABLE_DUAL\s+)\d+", rf"\g<1>{enable_dual}", text)
    text = re.sub(r"(#define\s+SWW_RAND_INIT\s+)\d+", rf"\g<1>{rand_init}", text)
    text = re.sub(r"(#define\s+SWW_SRAM_STAGE\s+)\d+", rf"\g<1>{sram_stage}", text)
    return text


def capture_serial(port: str, baud: int, out_path: Path, timeout_s: int = 180) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ser = serial.Serial(port, baud, timeout=1)
    try:
        ser.setDTR(False)
        ser.setRTS(True)
        time.sleep(0.1)
        ser.setRTS(False)

        lines = []
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            line = ser.readline().decode("utf-8", errors="replace")
            if not line:
                continue
            lines.append(line)
            if "Training done." in line:
                break
        else:
            raise TimeoutError(f"Timed out after {timeout_s}s waiting for 'Training done.'")

        out_path.write_text("".join(lines), encoding="utf-8")
    finally:
        ser.close()


def run_compare(group_dir: str) -> None:
    import importlib.util
    d = ROOT / "log" / group_dir
    single = d / "single.txt"
    dual = d / "dual.txt"
    if not (single.exists() and dual.exists()):
        return
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "compare_bench.py"),
        str(single),
        str(dual),
        "--md", str(d / "compare.md"),
        "--csv", str(d / "layers.csv"),
    ]
    if importlib.util.find_spec("matplotlib") is not None:
        cmd.extend(["--plot", str(d / "training_curves.png")])
    print(f"[compare] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ESP32-S3 benchmark suite")
    parser.add_argument("--port", default="COM9", help="Serial port (default: COM9)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--timeout", type=int, default=180, help="Per-run serial timeout in seconds")
    parser.add_argument("--only", nargs="*", help="Subset of experiment names to run")
    parser.add_argument("--no-compare", action="store_true", help="Skip compare_bench.py")
    args = parser.parse_args()

    pio = find_pio()
    orig_config = CONFIG_H.read_text(encoding="utf-8")
    selected = [e for e in EXPERIMENTS if not args.only or e[0] in args.only]

    try:
        for name, rel_out, dual, rand_init, sram_stage in selected:
            print(f"\n=== [{name}] ENABLE_DUAL={dual} SWW_RAND_INIT={rand_init} SWW_SRAM_STAGE={sram_stage} ===")
            CONFIG_H.write_text(
                set_config_macros(orig_config, dual, rand_init, sram_stage),
                encoding="utf-8",
            )
            subprocess.run(
                [pio, "run", "-e", "sww", "-t", "upload", "--upload-port", args.port],
                cwd=str(ROOT),
                check=True,
            )
            out_path = ROOT / rel_out
            capture_serial(args.port, args.baud, out_path, timeout_s=args.timeout)
            print(f"[{name}] Saved -> {out_path}")
    finally:
        CONFIG_H.write_text(orig_config, encoding="utf-8")

    if not args.no_compare:
        for grp in ("sww", "sww_rand", "sww_sram"):
            run_compare(grp)


if __name__ == "__main__":
    main()
