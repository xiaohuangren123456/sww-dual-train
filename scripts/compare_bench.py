#!/usr/bin/env python3
"""
compare_bench.py — ESP32-S3 单核 vs 双核训练日志解析、加速比对比与训练曲线绘制工具
====================================================================================
兼容 1-Epoch (`sww_bench`) 与多轮训练 (`sww_train`) 日志，支持任意模型与层数。

用法:
    python scripts/compare_bench.py log/sww/single.txt log/sww/dual.txt --md log/sww/compare.md --csv log/sww/layers.csv --plot log/sww/training_curves.png
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


def read_lines_auto(path: str):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace").splitlines()
    return raw.decode("utf-8-sig", errors="replace").splitlines()


def parse_bench_log(path: str):
    data = {
        "mode": "UNKNOWN",
        "samples": None,
        "avg_loss": None,
        "acc": None,
        "epoch_wall_ms": None,
        "total_wall_ms": None,
        "total_steps": None,
        "mean_opt_us": None,
        "mean_fwd_us": None,
        "mean_bwd_us": None,
        "mean_total_us": None,
        "pre_val": None,
        "pre_test": None,
        "post_test": None,
        "epochs": [],
        "FORWARD": [],
        "BACKWARD": [],
    }
    section = None

    re_mode = re.compile(r"(SINGLE|DUAL)\s+CORE\s+(?:1-EPOCH\s+BENCHMARK|\d+-EPOCH\s+SGD\s+TRAINING)", re.I)
    re_epoch1 = re.compile(
        r"Epoch done:\s*samples=(\d+),\s*avg_loss=([\d.]+),\s*acc=([\d.]+)%\s*\([^)]+\),\s*epoch_wall=([\d.]+)\s*ms"
    )
    re_mean1 = re.compile(
        r"Mean per-sample:\s*Forward=([\d.]+)\s*us,\s*Backward=([\d.]+)\s*us,\s*Total\(F\+B\)=([\d.]+)\s*us"
    )
    re_pre_val = re.compile(r"Val\s+eval\s+\(pre-train\)\s*:\s*val_loss=([\d.]+)\s*\|\s*val_acc=\s*([\d.]+)%")
    re_test = re.compile(r"Test\s+eval\s+\((pre-train|post-train)\)\s*:\s*test_loss=([\d.]+)\s*\|\s*test_acc=\s*([\d.]+)%")
    re_ep_train = re.compile(
        r"Epoch\s+(\d+)/(\d+)\s*\|\s*avg_loss=([-\w.]+)\s*\|\s*acc=\s*([\d.]+)%\s*\(\s*(\d+)/(\d+)\)\s*"
        r"(?:\|\s*val_loss=([-\w.]+)\s*\|\s*val_acc=\s*([\d.]+)%\s*\(\s*(\d+)/(\d+)\)\s*)?"
        r"\|\s*wall=([\d.]+)\s*ms\s*\(fwd=([\d.]+)\s*ms,\s*bwd=([\d.]+)\s*ms,\s*opt=([\d.]+)\s*ms\)"
    )
    re_train_fin = re.compile(
        r"Training finished:\s*\d+\s*epochs\s*\((\d+)\s*steps\),\s*total_wall=([\d.]+)\s*ms,\s*mean_opt=([\d.]+)\s*us/step"
    )
    re_sec = re.compile(r"-----\s+(FORWARD|BACKWARD)\s+Mean Layer Timing\s+\([^,]+,\s*(?:N|steps)=\d+,\s*mean_total=([\d.]+)\s*us\)")
    re_row = re.compile(
        r"(?:sww_bench|sww_train):\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%"
    )

    for line in read_lines_auto(path):
        m = re_mode.search(line)
        if m:
            data["mode"] = m.group(1).upper()
            continue
        m = re_pre_val.search(line)
        if m:
            data["pre_val"] = (float(m.group(1)), float(m.group(2)))
            continue
        m = re_test.search(line)
        if m:
            key = "pre_test" if m.group(1) == "pre-train" else "post_test"
            data[key] = (float(m.group(2)), float(m.group(3)))
            continue
        m = re_ep_train.search(line)
        if m:
            ep = {
                "epoch": int(m.group(1)),
                "total_epochs": int(m.group(2)),
                "train_loss": float(m.group(3)),
                "train_acc": float(m.group(4)),
                "samples": int(m.group(6)),
                "val_loss": float(m.group(7)) if m.group(7) else None,
                "val_acc": float(m.group(8)) if m.group(8) else None,
                "wall_ms": float(m.group(11)),
                "fwd_ms": float(m.group(12)),
                "bwd_ms": float(m.group(13)),
                "opt_ms": float(m.group(14)),
            }
            data["epochs"].append(ep)
            data["samples"] = ep["samples"]
            data["avg_loss"] = ep["train_loss"]
            data["acc"] = ep["train_acc"]
            continue
        m = re_train_fin.search(line)
        if m:
            data["total_steps"] = int(m.group(1))
            data["total_wall_ms"] = float(m.group(2))
            data["mean_opt_us"] = float(m.group(3))
            continue
        m = re_epoch1.search(line)
        if m:
            data["samples"] = int(m.group(1))
            data["avg_loss"] = float(m.group(2))
            data["acc"] = float(m.group(3))
            data["epoch_wall_ms"] = float(m.group(4))
            continue
        m = re_mean1.search(line)
        if m:
            data["mean_fwd_us"] = float(m.group(1))
            data["mean_bwd_us"] = float(m.group(2))
            data["mean_total_us"] = float(m.group(3))
            continue
        m = re_sec.search(line)
        if m:
            section = m.group(1)
            val = float(m.group(2))
            if section == "FORWARD":
                data["mean_fwd_us"] = val
            else:
                data["mean_bwd_us"] = val
            if data["mean_fwd_us"] is not None and data["mean_bwd_us"] is not None:
                data["mean_total_us"] = data["mean_fwd_us"] + data["mean_bwd_us"]
            continue
        if section and "------" in line and "slot" not in line and "----" in line:
            if len(data[section]) > 0:
                section = None
            continue
        if section:
            m = re_row.search(line)
            if m:
                data[section].append(
                    {
                        "slot": int(m.group(1)),
                        "li": int(m.group(2)),
                        "type": m.group(3),
                        "name": m.group(4),
                        "wall_us": float(m.group(5)),
                        "c0_us": float(m.group(6)),
                        "c1_us": float(m.group(7)),
                        "imbal_pct": float(m.group(8)),
                    }
                )
    return data


def safe_div(a, b):
    return (a / b) if (a is not None and b is not None and b > 0) else 0.0


def summarize_by_op(rows_s, rows_d, total_s, total_d):
    agg_s = defaultdict(float)
    agg_d = defaultdict(float)
    order = []
    for rs, rd in zip(rows_s, rows_d):
        t = rs["type"]
        if t not in agg_s:
            order.append(t)
        agg_s[t] += rs["wall_us"]
        agg_d[t] += rd["wall_us"]

    out = []
    for t in order:
        ws = agg_s[t]
        wd = agg_d[t]
        out.append(
            {
                "type": t,
                "single_us": ws,
                "single_pct": safe_div(ws * 100.0, total_s),
                "dual_us": wd,
                "dual_pct": safe_div(wd * 100.0, total_d),
                "speedup": safe_div(ws, wd),
            }
        )
    return out


def plot_curves(dual_or_single, out_path: str):
    eps = dual_or_single["epochs"]
    if not eps:
        print("[Plot] 未检测到多轮训练 epoch 记录，跳过绘图。")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [e["epoch"] for e in eps]
    tr_loss = [e["train_loss"] for e in eps]
    tr_acc = [e["train_acc"] for e in eps]
    has_val = all(e["val_loss"] is not None for e in eps)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=150)

    # Loss subplot
    ax1.plot(xs, tr_loss, marker="o", linewidth=2, label="Train Loss")
    if has_val:
        val_loss = [e["val_loss"] for e in eps]
        ax1.plot(xs, val_loss, marker="s", linewidth=2, linestyle="--", label="Val Loss")
    if dual_or_single["pre_test"]:
        ax1.scatter([0], [dual_or_single["pre_test"][0]], marker="^", s=70, label="Pre-train Test")
    if dual_or_single["post_test"]:
        ax1.scatter([xs[-1]], [dual_or_single["post_test"][0]], marker="*", s=110, label="Post-train Test")
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Accuracy subplot
    all_accs = list(tr_acc)
    ax2.plot(xs, tr_acc, marker="o", linewidth=2, label="Train Acc")
    if has_val:
        val_acc = [e["val_acc"] for e in eps]
        all_accs.extend(val_acc)
        ax2.plot(xs, val_acc, marker="s", linewidth=2, linestyle="--", label="Val Acc")
    if dual_or_single["pre_test"]:
        all_accs.append(dual_or_single["pre_test"][1])
        ax2.scatter([0], [dual_or_single["pre_test"][1]], marker="^", s=70, label="Pre-train Test")
    if dual_or_single["post_test"]:
        all_accs.append(dual_or_single["post_test"][1])
        ax2.scatter([xs[-1]], [dual_or_single["post_test"][1]], marker="*", s=110, label="Post-train Test")
    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(max(0.0, min(all_accs) - 5.0), 101.0)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close(fig)
    print(f"[Saved Plot] {out_path}")


def build_markdown(single, dual):
    lines = []
    lines.append("# ESP32-S3 单核 vs 双核 性能与训练效果对比报告\n")
    lines.append("## 1. 整体对比汇总\n")
    lines.append(f"- **每轮训练样本数**: `{single['samples']}`")
    if single["total_steps"]:
        lines.append(f"- **总训练步数**: `{single['total_steps']}`")

    lines.append("\n| 指标 | 单核 | 双核 | 加速比 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    if single["total_wall_ms"] and dual["total_wall_ms"]:
        lines.append(
            f"| **总训练墙钟时间** | `{single['total_wall_ms']:.2f} ms` | `{dual['total_wall_ms']:.2f} ms` | "
            f"**{safe_div(single['total_wall_ms'], dual['total_wall_ms']):.2f}x** |"
        )
    elif single["epoch_wall_ms"] and dual["epoch_wall_ms"]:
        lines.append(
            f"| **Epoch 总墙钟时间** | `{single['epoch_wall_ms']:.2f} ms` | `{dual['epoch_wall_ms']:.2f} ms` | "
            f"**{safe_div(single['epoch_wall_ms'], dual['epoch_wall_ms']):.2f}x** |"
        )
    lines.append(
        f"| **单样本平均 Forward** | `{single['mean_fwd_us']:.2f} us` | `{dual['mean_fwd_us']:.2f} us` | "
        f"**{safe_div(single['mean_fwd_us'], dual['mean_fwd_us']):.2f}x** |"
    )
    lines.append(
        f"| **单样本平均 Backward** | `{single['mean_bwd_us']:.2f} us` | `{dual['mean_bwd_us']:.2f} us` | "
        f"**{safe_div(single['mean_bwd_us'], dual['mean_bwd_us']):.2f}x** |"
    )
    lines.append(
        f"| **单样本平均 F+B** | `{single['mean_total_us']:.2f} us` | `{dual['mean_total_us']:.2f} us` | "
        f"**{safe_div(single['mean_total_us'], dual['mean_total_us']):.2f}x** |"
    )
    if single["mean_opt_us"] and dual["mean_opt_us"]:
        lines.append(
            f"| **单步平均 Optimizer** | `{single['mean_opt_us']:.2f} us` | `{dual['mean_opt_us']:.2f} us` | "
            f"{safe_div(single['mean_opt_us'], dual['mean_opt_us']):.2f}x |"
        )

    if dual["pre_test"] or dual["post_test"]:
        lines.append("\n### 验证集 / 测试集评估汇总\n")
        if dual["pre_val"]:
            lines.append(f"- **训练前 Val**: `loss={dual['pre_val'][0]:.6f}`, `acc={dual['pre_val'][1]:.2f}%`")
        if dual["pre_test"]:
            lines.append(f"- **训练前 Test**: `loss={dual['pre_test'][0]:.6f}`, `acc={dual['pre_test'][1]:.2f}%`")
        if dual["post_test"]:
            lines.append(f"- **训练后 Test**: `loss={dual['post_test'][0]:.6f}`, `acc={dual['post_test'][1]:.2f}%`")

    if single["epochs"] and dual["epochs"]:
        lines.append("\n## 2. 逐轮训练收敛与耗时对比\n")
        lines.append("| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | 单核 wall (ms) | 双核 wall (ms) | 加速比 |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for es, ed in zip(single["epochs"], dual["epochs"]):
            vl = f"{ed['val_loss']:.6f}" if ed["val_loss"] is not None else "-"
            va = f"{ed['val_acc']:.2f}%" if ed["val_acc"] is not None else "-"
            sp = safe_div(es["wall_ms"], ed["wall_ms"])
            lines.append(
                f"| {ed['epoch']} | {ed['train_loss']:.6f} | {ed['train_acc']:.2f}% | "
                f"{vl} | {va} | {es['wall_ms']:.2f} | {ed['wall_ms']:.2f} | **{sp:.2f}x** |"
            )

    csv_rows = []
    for stage, tot_key in [("FORWARD", "mean_fwd_us"), ("BACKWARD", "mean_bwd_us")]:
        rows_s = single[stage]
        rows_d = dual[stage]
        assert len(rows_s) == len(rows_d), f"{stage} 层数不一致: {len(rows_s)} vs {len(rows_d)}"

        lines.append(f"\n## 3. {stage} 逐层均值耗时对比 (us)\n")
        lines.append("| slot | li | 算子类型 | 层名 | 单核 wall | 双核 wall | 加速比 | 双核 C0 | 双核 C1 | 负载差距占比 |")
        lines.append("| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

        for rs, rd in zip(rows_s, rows_d):
            assert rs["name"] == rd["name"], f"层名不匹配: {rs['name']} vs {rd['name']}"
            sp = safe_div(rs["wall_us"], rd["wall_us"])
            lines.append(
                f"| {rs['slot']} | {rs['li']} | {rs['type']} | {rs['name']} | "
                f"{rs['wall_us']:.2f} | {rd['wall_us']:.2f} | **{sp:.2f}x** | "
                f"{rd['c0_us']:.2f} | {rd['c1_us']:.2f} | {rd['imbal_pct']:.2f}% |"
            )
            csv_rows.append(
                {
                    "stage": stage,
                    "slot": rs["slot"],
                    "li": rs["li"],
                    "type": rs["type"],
                    "name": rs["name"],
                    "single_wall_us": f"{rs['wall_us']:.2f}",
                    "dual_wall_us": f"{rd['wall_us']:.2f}",
                    "speedup": f"{sp:.4f}",
                    "dual_core0_us": f"{rd['c0_us']:.2f}",
                    "dual_core1_us": f"{rd['c1_us']:.2f}",
                    "imbalance_pct": f"{rd['imbal_pct']:.2f}",
                }
            )

        lines.append(f"\n### {stage} 按算子类型汇总\n")
        lines.append("| 算子类型 | 单核累计 (us) | 单核占比 | 双核累计 (us) | 双核占比 | 加速比 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for item in summarize_by_op(rows_s, rows_d, single[tot_key], dual[tot_key]):
            lines.append(
                f"| {item['type']} | {item['single_us']:.2f} | {item['single_pct']:.2f}% | "
                f"{item['dual_us']:.2f} | {item['dual_pct']:.2f}% | **{item['speedup']:.2f}x** |"
            )

    return "\n".join(lines) + "\n", csv_rows


def main():
    ap = argparse.ArgumentParser(description="对比 ESP32-S3 单核与双核训练日志并绘制 Loss/Acc 曲线")
    ap.add_argument("single_log", help="单核日志路径")
    ap.add_argument("dual_log", help="双核日志路径")
    ap.add_argument("--md", default="", help="可选：保存 Markdown 对比报告路径")
    ap.add_argument("--csv", default="", help="可选：保存逐层 CSV 明细路径")
    ap.add_argument("--plot", default="", help="可选：保存 Loss/Accuracy 训练曲线 PNG 路径")
    args = ap.parse_args()

    single = parse_bench_log(args.single_log)
    dual = parse_bench_log(args.dual_log)

    md_text, csv_rows = build_markdown(single, dual)
    print(md_text)

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md_text, encoding="utf-8")
        print(f"[Saved Markdown] {args.md}")

    if args.csv and csv_rows:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"[Saved CSV] {args.csv}")

    if args.plot:
        plot_curves(dual if dual["epochs"] else single, args.plot)


if __name__ == "__main__":
    main()
