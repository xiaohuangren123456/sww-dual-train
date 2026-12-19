import sys, time, serial

port, out, timeout = sys.argv[1], sys.argv[2], float(sys.argv[3])
end = time.time() + timeout
with open(out, "w", encoding="utf-8", errors="replace") as f:
    ser = None
    while time.time() < end:
        try:
            if ser is None:
                ser = serial.Serial(port, 115200, timeout=1)
            line = ser.readline().decode("utf-8", errors="replace")
        except Exception:
            if ser:
                try: ser.close()
                except Exception: pass
            ser = None
            time.sleep(0.5)
            continue
        if line:
            f.write(line); f.flush()
            if "Benchmark done." in line or "Guru Meditation" in line or "abort()" in line:
                time.sleep(2)
                f.write(ser.read(4096).decode("utf-8", errors="replace"))
                break
